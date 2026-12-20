
import csv, io, sys
from pathlib import Path
import numpy as np, pydicom, torch, torch.nn.functional as F
from PIL import Image
from pydicom.pixels import apply_modality_lut, apply_voi_lut
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from torchvision.models import resnet18

CLASSES, SIZE = ["normal", "pneumonia"], 128

def load_model(path="model.pt"):
    model = resnet18()
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()

def read_dicom(source):
    """Ruta o bytes. Devuelve imagen 2D uint8."""
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    ds = pydicom.dcmread(source)
    arr = apply_modality_lut(ds.pixel_array, ds)
    window = "WindowCenter" in ds or "VOILUTSequence" in ds
    if window:
        arr = apply_voi_lut(arr, ds)
    arr = arr.astype(np.float32)
    if arr.ndim != 2:
        raise ValueError("Solo DICOM 2D en escala de grises")
    if window or ds.BitsStored != 8:
        arr = (arr - arr.min()) / max(float(np.ptp(arr)), 1e-6) * 255
    if ds.PhotometricInterpretation == "MONOCHROME1":
        arr = 255 - arr
    return np.clip(arr, 0, 255).astype(np.uint8)

def preprocess(img):
    img = Image.fromarray(img).resize((SIZE, SIZE), Image.BILINEAR)
    x = torch.from_numpy(np.array(img, dtype=np.float32) / 255).expand(3, -1, -1)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return ((x - mean) / std).unsqueeze(0)

def predict(model, img):
    with torch.no_grad():
        p = model(preprocess(img)).softmax(1)[0].numpy()
    return {"class": CLASSES[int(p.argmax())], "prob_pneumonia": float(p[1])}

def explain(model, img):
    """Grad-CAM. Devuelve (predicción, imagen RGB con el mapa de calor)."""
    out = predict(model, img)
    x = preprocess(img)
    a = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    feat = model.layer3(model.layer2(model.layer1(a)))
    logits = model.fc(torch.flatten(model.avgpool(model.layer4(feat)), 1))
    grad = torch.autograd.grad(logits[0, CLASSES.index(out["class"])], feat)[0]
    cam = F.relu((grad.mean((2, 3), keepdim=True) * feat).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=img.shape, mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = cam.detach().numpy()
    heat = np.stack([np.clip(1.5 - abs(4 * cam - k), 0, 1) for k in (3, 2, 1)], -1) * 255
    rgb = 0.6 * np.stack([img] * 3, -1) + 0.4 * heat
    return out, rgb.astype(np.uint8)

def evaluate(model, folder):
    folder = Path(folder)
    with open(folder / "labels.csv") as f:
        rows = list(csv.DictReader(f))
    y = [int(r["label"]) for r in rows]
    p = [predict(model, read_dicom(folder / r["file"]))["prob_pneumonia"] for r in rows]
    pred = [int(v > 0.5) for v in p]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"n": len(y), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "auc": float(roc_auc_score(y, p)),
            "sensitivity": float(tp / (tp + fn)), "specificity": float(tn / (tn + fp))}

if __name__ == "__main__":   # python xai.py imagen.dcm
    out, rgb = explain(load_model(), read_dicom(sys.argv[1]))
    Image.fromarray(rgb).save("gradcam.png")
    print(out)

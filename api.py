from __future__ import annotations
import sqlite3
from datetime import datetime, timezone
import base64
import io
import threading
from pathlib import Path
import torch

import csv

from fastapi.responses import StreamingResponse

import os
import psycopg
from psycopg.rows import dict_row

from fastapi.responses import FileResponse
from PIL import Image
from xai import explain, load_model, read_dicom
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

ROOT = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

app = FastAPI(title="CT DICOM Demo", version="0.1.0")
model = load_model(str(ROOT / "model.pt"))
inference_lock = threading.Lock()

DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_PATH = DATA_DIR / "analyses.db"
DATABASE_URL = os.getenv("DATABASE_URL")

MODEL_VERSION = "demo-v1"

def init_database():
    if DATABASE_URL:
        with psycopg.connect(DATABASE_URL) as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS analyses (
                    id BIGSERIAL PRIMARY KEY,
                    created_at TIMESTAMPTZ NOT NULL,
                    prediction TEXT NOT NULL,
                    prob_pneumonia DOUBLE PRECISION NOT NULL,
                    model_version TEXT NOT NULL
                )
            """)
    else:
        with sqlite3.connect(DATABASE_PATH) as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    prob_pneumonia REAL NOT NULL,
                    model_version TEXT NOT NULL
                )
            """)


def save_analysis(prediction: str, prob_pneumonia: float):
    now = datetime.now(timezone.utc)
    created_at = now.isoformat(timespec="seconds")

    if DATABASE_URL:
        with psycopg.connect(DATABASE_URL) as connection:
            cursor = connection.execute(
                """
                INSERT INTO analyses
                    (created_at, prediction, prob_pneumonia, model_version)
                VALUES (%s, %s, %s, %s)
                RETURNING id
                """,
                (now, prediction, prob_pneumonia, MODEL_VERSION),
            )
            analysis_id = cursor.fetchone()[0]
    else:
        with sqlite3.connect(DATABASE_PATH, timeout=30) as connection:
            cursor = connection.execute(
                """
                INSERT INTO analyses
                    (created_at, prediction, prob_pneumonia, model_version)
                VALUES (?, ?, ?, ?)
                """,
                (created_at, prediction, prob_pneumonia, MODEL_VERSION),
            )
            analysis_id = cursor.lastrowid

    return analysis_id, created_at


init_database()


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health():
    if DATABASE_URL:
        with psycopg.connect(DATABASE_URL) as connection:
            connection.execute("SELECT 1")
        database_backend = "postgresql"
    else:
        with sqlite3.connect(DATABASE_PATH) as connection:
            connection.execute("SELECT 1")
        database_backend = "sqlite"

    return {
        "status": "ok",
        "model_loaded": True,
        "device": "cpu",
        "database_backend": database_backend,
    }

@app.get("/analyses")
def list_analyses(limit: int = Query(default=20, ge=1, le=100)):
    if DATABASE_URL:
        with psycopg.connect(DATABASE_URL, row_factory=dict_row) as connection:
            rows = connection.execute(
                """
                SELECT id, created_at, prediction, prob_pneumonia, model_version
                FROM analyses
                ORDER BY id DESC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
    else:
        with sqlite3.connect(DATABASE_PATH) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT id, created_at, prediction, prob_pneumonia, model_version
                FROM analyses
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

    return {"analyses": [dict(row) for row in rows]}

@app.get("/analyses/export.csv")
def export_analyses_csv():
    query = """
        SELECT id, created_at, prediction, prob_pneumonia, model_version
        FROM analyses
        ORDER BY id DESC
    """

    if DATABASE_URL:
        with psycopg.connect(DATABASE_URL, row_factory=dict_row) as connection:
            rows = connection.execute(query).fetchall()
    else:
        with sqlite3.connect(DATABASE_PATH) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(query).fetchall()

    output = io.StringIO(newline="")
    output.write("\ufeff")  # Helps Excel recognize UTF-8.
    writer = csv.writer(output)

    writer.writerow([
        "ID",
        "Created at",
        "Prediction",
        "Pneumonia probability",
        "Model version",
    ])

    for row in rows:
        writer.writerow([
            row["id"],
            row["created_at"],
            row["prediction"],
            row["prob_pneumonia"],
            row["model_version"],
        ])

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": "attachment; filename=analysis_history.csv"
        },
    )

@app.post("/predict")
async def predict_dicom(file: UploadFile = File(...)):
    filename = (file.filename or "").lower()
    if not filename.endswith((".dcm", ".dicom")):
        raise HTTPException(status_code=400, detail="Sube un archivo DICOM individual (.dcm o .dicom).")

    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="El archivo supera el límite de 25 MB.")
    if not raw:
        raise HTTPException(status_code=400, detail="El archivo está vacío.")

    try:
        image = read_dicom(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"No pude leer este DICOM: {exc}") from exc

    try:
        # El modelo es compartido; serializamos la inferencia para esta demo local.
        with inference_lock, torch.inference_mode(False):
            result, overlay = explain(model, image)
        buffer = io.BytesIO()
        Image.fromarray(overlay).save(buffer, format="PNG")
        gradcam = base64.b64encode(buffer.getvalue()).decode("ascii")

        analysis_id, created_at = save_analysis(
            prediction=result["class"],
            prob_pneumonia=result["prob_pneumonia"],
        )

        return {
            "analysis_id": analysis_id,
            "created_at": created_at,
            "prediction": result["class"],
            "prob_pneumonia": result["prob_pneumonia"],
            "gradcam_png_base64": gradcam,
            "filename": file.filename,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error durante la inferencia: {exc}") from exc

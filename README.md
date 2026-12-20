# CT DICOM AI Demo

A small, Dockerized web application for exploring how an existing PyTorch image-classification model can be served through an API and a browser interface.

> **Educational prototype only.** This project is not a medical device and must not be used to diagnose patients or guide clinical decisions. Use only public, de-identified sample data. Do not upload real patient studies.

## Overview

The application accepts one 2D DICOM image, runs the provided model, and returns a predicted class (`normal` or `pneumonia`), the model's pneumonia score, and a Grad-CAM visualization. It records analysis metadata in a local SQLite database.

The project focuses on application engineering around an existing model: serving inference with FastAPI, presenting results in a web page, recording a simple history, and packaging the service with Docker.

## Features

- Upload one `.dcm` or `.dicom` image (up to 25 MB).
- Run CPU inference with the included PyTorch checkpoint.
- Display the prediction, pneumonia score, and Grad-CAM overlay.
- Save analysis ID, timestamp, prediction, score, and model version to SQLite.
- Browse recent analyses in the web interface.
- Run the API and frontend together in a Docker container.

## Architecture

```text
Browser (static/index.html)
        | POST /predict (DICOM upload)
        v
FastAPI (api.py) ---> xai.py + model.pt
        |
        +-----------> SQLite (data/analyses.db)
        |
        +-----------> prediction + Grad-CAM response
```

## Technology

- Python 3.11
- FastAPI and Uvicorn
- PyTorch / Torchvision (CPU build)
- pydicom, Pillow, NumPy, scikit-learn
- SQLite
- Docker and Docker Compose
- HTML, CSS, and browser JavaScript

## Project structure

```text
.
├── api.py                 # FastAPI routes and SQLite history
├── xai.py                 # DICOM reading, model loading, and Grad-CAM
├── model.pt               # Trained model checkpoint
├── static/
│   └── index.html         # Browser interface
├── data/                  # Runtime SQLite data; do not commit
├── Dockerfile             # Image build and Uvicorn startup instructions
├── docker-compose.yml     # Local container configuration
├── requirements-web.txt   # Web/API Python dependencies
└── .dockerignore
```

## Run locally with Docker

1. Install and start Docker Desktop.
2. From the project folder (the folder containing `docker-compose.yml`), run:

   ```bash
   docker compose up --build
   ```

3. Open [http://localhost:8000](http://localhost:8000).
4. Upload a sample DICOM file to view a prediction and Grad-CAM map.

Stop the service with `Ctrl+C` in the terminal. The Compose configuration mounts `./data` into the container so the local SQLite history can persist between container runs.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Serves the web interface. |
| `GET` | `/health` | Returns a basic application health response. |
| `GET` | `/analyses?limit=20` | Returns recent analysis metadata. |
| `POST` | `/predict` | Accepts a DICOM file as multipart form data under the field `file`; returns the prediction and Grad-CAM image as Base64. |

Interactive API documentation is available at [http://localhost:8000/docs](http://localhost:8000/docs).

## Scope and limitations

- The current interface processes one 2D DICOM file per request, not a complete CT study or series.
- The predicted label and score are outputs of an experimental model; they are not clinical probabilities or diagnoses.
- Grad-CAM is a visualization of model sensitivity, not proof that the prediction is correct or medically meaningful.
- The SQLite history stores result metadata only. It does not store uploaded DICOM files or Grad-CAM images.
- SQLite is suitable for this local learning prototype. A cloud deployment that needs durable history should use a managed database such as PostgreSQL.
- Authentication, production monitoring, and clinical validation are outside the current scope.

## Cloud deployment status

The app has been packaged and run locally with Docker. Cloud deployment and managed PostgreSQL integration are planned next steps.

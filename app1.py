"""
ALL (Acute Lymphoblastic Leukemia) Detection API
FastAPI backend — receives blood smear images, returns prediction
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import io
import time
import numpy as np
from PIL import Image
import os

from model import load_model, predict_image
from preprocess import preprocess_image

app = FastAPI(
    title="ALL Leukemia Detector API",
    description="Detects Acute Lymphoblastic Leukemia blasts from blood smear images using CNN",
    version="1.0.0"
)

# CORS first
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
app.mount("/static", StaticFiles(directory="frontend"), name="static")

# Serve frontend at root
@app.get("/")
def serve_frontend():
    return FileResponse("frontend/index.html")

# Load model once at startup
model = None

@app.on_event("startup")
async def startup_event():
    global model
    print("[INFO] Loading model...")
    model = load_model()
    print("[INFO] Model ready.")

@app.get("/health")
def health():
    return {"model_loaded": model is not None}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(status_code=400, detail="Only JPEG or PNG images are accepted.")

    contents = await file.read()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image too large. Max 10 MB.")

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    img_array = preprocess_image(image)

    start = time.perf_counter()
    label, confidence, probs = predict_image(model, img_array)
    elapsed_ms = (time.perf_counter() - start) * 1000

    return JSONResponse({
        "label": label,
        "confidence": round(float(confidence), 4),
        "class_probabilities": {
            "ALL":    round(float(probs[1]), 4),
            "Normal": round(float(probs[0]), 4),
        },
        "inference_time_ms": round(elapsed_ms, 2),
    })

if __name__ == "__main__":
    uvicorn.run("app1:app", host="0.0.0.0", port=8000, reload=True)
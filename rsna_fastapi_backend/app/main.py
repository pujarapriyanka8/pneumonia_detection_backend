"""Local research API. Model inference is loaded only when requested."""
import io
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="RSNA Research Demo — seed 42, 60/30/10", version="1.0.0")
app.add_middleware(CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv(
        "RSNA_ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if origin.strip()],
    allow_methods=["GET", "POST"], allow_headers=["*"], allow_credentials=False)


@lru_cache(maxsize=1)
def get_service():
    required = ["configuration.json"] + [f"M{i}_weights.pt" for i in range(1, 5)]
    missing = [name for name in required if not (ROOT / "models" / name).is_file()]
    if missing:
        raise HTTPException(503, "Import original model files first: " + ", ".join(missing))
    from app.inference import InferenceService
    return InferenceService(ROOT / "models")


@app.get("/")
def home():
    return {"status": "running", "documentation": "/docs", "health": "/health", "prediction": "/predict"}


@app.get("/health")
def health():
    names = ["configuration.json", "demographic_background.json"] + [f"M{i}_weights.pt" for i in range(1, 5)]
    present = {name: (ROOT / "models" / name).is_file() for name in names}
    return {"status": "running", "protocol": "60_30_10", "seed": 42,
            "files_available": present, "all_required_files_available": all(present.values()),
            "model_inference_verified": False,
            "verification": "Run verify_models.py to compare all models to saved validation scores."}


@app.get("/models")
def models(service=Depends(get_service)):
    return {"models": [{"id": name, "threshold": item["threshold"],
                        "uses_demographics": item["uses_demographics"],
                        "supports_shap": item["uses_demographics"] and getattr(service, "shap_background", None) is not None}
                       for name, item in service.settings.items()]}


@app.post("/predict")
def predict(image: UploadFile = File(...),
            model_name: Literal["M1", "M2", "M3", "M4"] = Form(...),
            age: Optional[float] = Form(None), sex: Optional[str] = Form(None),
            include_gradcam: bool = Form(False), include_shap: bool = Form(False),
            service=Depends(get_service)):
    try:
        payload = image.file.read(8 * 1024 * 1024 + 1)
    finally:
        image.file.close()
    if len(payload) > 8 * 1024 * 1024:
        raise HTTPException(413, "Maximum upload size is 8 MB.")
    try:
        with Image.open(io.BytesIO(payload)) as source:
            if source.format != "PNG" or source.size != (224, 224):
                raise HTTPException(422, "Use a prepared 224 x 224 PNG from the experiment.")
            rgb = source.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(422, "The image cannot be read.")
    try:
        return service.predict(rgb, model_name, age, sex, include_gradcam, include_shap)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error

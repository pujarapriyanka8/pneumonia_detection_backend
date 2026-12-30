"""Compare local CPU predictions and Grad-CAM scores with saved validation scores."""
import json
from pathlib import Path
from PIL import Image
from app.inference import InferenceService

ROOT = Path(__file__).resolve().parent
with open(ROOT / "samples" / "validation_case.json", encoding="utf-8") as file:
    case = json.load(file)
service = InferenceService(ROOT / "models")
with Image.open(ROOT / "samples" / "validation_case.png") as image:
    image = image.convert("RGB")
    for name, expected in case["expected"].items():
        result = service.predict(image, name, case["age"], case["sex"], False)
        explained = service.predict(image, name, case["age"], case["sex"], True)
        difference = abs(result["positive_score"] - expected["score"])
        if difference > 0.0001:
            raise RuntimeError(f"{name}: notebook/CPU score difference {difference}; investigate before using the demo.")
        if abs(result["positive_score"] - explained["positive_score"]) > 0.00001:
            raise RuntimeError(f"{name}: Grad-CAM changed prediction.")
        if result["predicted_target"] != expected["prediction"]:
            raise RuntimeError(f"{name}: classification differs from notebook.")
        print(f"{name}: weights, saved score, classification and Grad-CAM score verified; difference={difference:.8f}")
print("All four models passed the included validation-case parity check.")

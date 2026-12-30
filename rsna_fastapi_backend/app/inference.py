"""Architectures match the inspected 60/30/10 checkpoint keys."""
import base64
import hashlib
import io
import json
import threading

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision import transforms
from torchvision.models import densenet121, resnet50
from app.shapley import explain_two_features


def head(features):
    return nn.Sequential(nn.Linear(features, 128), nn.ReLU(),
                         nn.Dropout(0.2), nn.Linear(128, 1))


class CombinedModel(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        if architecture == "densenet":
            self.image_model = densenet121(weights=None)
            features = self.image_model.classifier.in_features
            self.image_model.classifier = nn.Identity()
        else:
            self.image_model = resnet50(weights=None)
            features = self.image_model.fc.in_features
            self.image_model.fc = nn.Identity()
        self.demographic_branch = nn.Sequential(nn.Linear(2, 32), nn.ReLU())
        self.classifier = head(features + 32)

    def forward(self, image, demographics):
        return self.classifier(torch.cat([
            self.image_model(image), self.demographic_branch(demographics)
        ], dim=1))


class InferenceService:
    def __init__(self, model_dir):
        self.model_dir = model_dir
        with open(model_dir / "configuration.json", encoding="utf-8") as file:
            config = json.load(file)
        self.preprocessing = config["preprocessing"]
        self.settings = config["models"]
        if set(self.settings) != {"M1", "M2", "M3", "M4"}:
            raise RuntimeError("Expected all four CNN models.")
        for item in self.settings.values():
            if item["seed"] != 42 or item["protocol"] != "60_30_10":
                raise RuntimeError("Wrong seed or split in model configuration.")
            if not 0 <= float(item["threshold"]) <= 1:
                raise RuntimeError("Invalid threshold.")
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(self.preprocessing["normalization_mean"],
                                 self.preprocessing["normalization_std"])
        ])
        self.cache = {}
        self.lock = threading.Lock()
        self.shap_background = None
        background_path = model_dir / "demographic_background.json"
        if background_path.is_file():
            background = json.loads(background_path.read_text(encoding="utf-8"))
            if (background["protocol"] != "60_30_10" or background["seed"] != 42
                    or background["source"] != "training patients only"
                    or background["features"] != ["age_scaled", "sex_numeric"]):
                raise RuntimeError("Invalid demographic explanation background metadata.")
            values = np.asarray(background["values"], dtype=np.float32)
            if (values.ndim != 2 or values.shape[1] != 2 or not len(values)
                    or not np.isfinite(values).all() or not np.isin(values[:, 1], [0, 1]).all()):
                raise RuntimeError("Invalid demographic explanation background values.")
            self.shap_background = values

    def explain_demographics(self, model, tensor, demographics):
        if self.shap_background is None:
            raise ValueError("Training-background export is missing. Run the app completion export first.")
        with torch.inference_mode():
            embedding = model.image_model(tensor).detach()
        def fixed_image_logit(values):
            values = np.asarray(values, dtype=np.float32)
            with torch.inference_mode():
                demo = model.demographic_branch(torch.from_numpy(values))
                image_features = embedding.expand(len(values), -1)
                logits = model.classifier(torch.cat([image_features, demo], dim=1))
            return logits.reshape(-1).cpu().numpy().astype(float)
        explanation = explain_two_features(
            fixed_image_logit, demographics.detach().cpu().numpy(), self.shap_background)
        if explanation["additivity_error"] > 1e-5:
            raise RuntimeError("Demographic explanation additivity check failed.")
        return {**explanation, "feature_names": ["Scaled age", "Recorded sex"],
                "method": "Exact interventional SHAP; all four demographic coalitions",
                "units": "positive-class logit", "image_held_fixed": True,
                "background_patients": len(self.shap_background),
                "background_source": "training patients only",
                "note": "Local model associations relative to this background; not causal effects or a comparison with the image-only model."}

    def load_model(self, name):
        if name in self.cache:
            return self.cache[name]
        settings = self.settings[name]
        path = self.model_dir / settings["weights_file"]
        digest = hashlib.sha256()
        with open(path, "rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != settings["weights_sha256"]:
            raise RuntimeError(f"{name}: weight checksum mismatch.")
        if name == "M1":
            model = densenet121(weights=None)
            model.classifier = head(1024)
            target = model.features.denseblock4
        elif name == "M2":
            model = CombinedModel("densenet")
            target = model.image_model.features.denseblock4
        elif name == "M3":
            model = resnet50(weights=None)
            model.fc = head(2048)
            target = model.layer4
        else:
            model = CombinedModel("resnet")
            target = model.image_model.layer4
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval().requires_grad_(False)
        self.cache[name] = (model, target)
        return model, target

    def demographics(self, age, sex):
        if sex is None or sex.strip().upper() not in {"F", "M"}:
            raise ValueError("Recorded sex F or M is required for M2/M4.")
        if age is not None and not np.isfinite(age):
            raise ValueError("Age must be finite or omitted.")
        low, high = self.preprocessing["age_valid_range_years"]
        imputed = age is None or age < low or age > high
        used_age = self.preprocessing["age_median"] if imputed else age
        scaled = ((used_age - self.preprocessing["age_mean"])
                  / self.preprocessing["age_std"])
        sex_number = self.preprocessing["sex_mapping"][sex.strip().upper()]
        return torch.tensor([[scaled, sex_number]], dtype=torch.float32), imputed

    @staticmethod
    def overlay(image, cam):
        original = np.asarray(image).astype(np.float32) / 255
        heat = np.stack([cam, 0.3 * cam, np.zeros_like(cam)], axis=-1)
        opacity = 0.45 * cam[..., None]
        pixels = np.uint8(np.clip(original * (1-opacity) + heat * opacity, 0, 1) * 255)
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    def predict(self, image, name, age=None, sex=None, include_gradcam=False, include_shap=False):
        if name not in self.settings:
            raise ValueError("Unknown model.")
        if image.size != (224, 224):
            raise ValueError("Use a prepared 224 x 224 image.")
        image = image.convert("RGB")
        tensor = self.transform(image).unsqueeze(0)
        demographics, imputed = None, None
        if self.settings[name]["uses_demographics"]:
            demographics, imputed = self.demographics(age, sex)
        if include_shap and demographics is None:
            raise ValueError("Demographic SHAP is available for M2 and M4 only.")
        cam = None
        explanation = None
        with self.lock:
            model, target = self.load_model(name)
            def forward():
                output = model(tensor) if demographics is None else model(tensor, demographics)
                return output.reshape(-1)[0]
            if not include_gradcam:
                with torch.inference_mode():
                    score = float(torch.sigmoid(forward()).item())
            else:
                captured = {}
                def capture(module, inputs, output):
                    captured["activation"] = output
                handle = target.register_forward_hook(capture)
                try:
                    with torch.enable_grad():
                        tensor = tensor.requires_grad_(True)
                        logit = forward()
                        activation = captured["activation"]
                        gradient = torch.autograd.grad(logit, activation)[0]
                        weights = gradient.mean(dim=(2, 3), keepdim=True)
                        raw = F.relu((weights * activation).sum(dim=1, keepdim=True))
                        raw = F.interpolate(raw, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
                        maximum = float(raw.max().detach())
                        if maximum > 0:
                            raw = raw / maximum
                        cam = raw.detach().numpy()
                        score = float(torch.sigmoid(logit).detach())
                finally:
                    handle.remove()
            if include_shap:
                explanation = self.explain_demographics(model, tensor.detach(), demographics)
                explained_score = float(torch.sigmoid(torch.tensor(explanation["model_logit"])))
                if abs(explained_score - score) > 1e-5:
                    raise RuntimeError("Explanation and prediction scores disagree.")
        if not np.isfinite(score):
            raise RuntimeError("Non-finite prediction.")
        threshold = float(self.settings[name]["threshold"])
        return {"model": name, "seed": 42, "protocol": "60_30_10",
                "positive_score": score, "threshold": threshold,
                "predicted_target": int(score >= threshold),
                "classification": "Positive lung-opacity classification" if score >= threshold else "Negative lung-opacity classification",
                "uses_demographics": self.settings[name]["uses_demographics"],
                "age_imputed": imputed,
                "gradcam_target": "positive-class logit" if cam is not None else None,
                "zero_heatmap": bool(cam.max() == 0) if cam is not None else None,
                "gradcam_overlay_base64": self.overlay(image, cam) if cam is not None else None,
                "demographic_shap": explanation,
                "note": (
    "Research demonstration only. "
    "Model scores are not calibrated clinical probabilities, "
    "and Grad-CAM does not establish accurate opacity localisation."
)}

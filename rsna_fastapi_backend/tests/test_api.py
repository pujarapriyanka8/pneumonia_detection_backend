"""API validation tests use a fake service, never fake trained weights."""
import io
import unittest
from PIL import Image
from fastapi.testclient import TestClient
from app.main import app, get_service


class FakeService:
    settings = {name: {"threshold": 0.5, "uses_demographics": name in ["M2", "M4"]}
                for name in ["M1", "M2", "M3", "M4"]}
    def predict(self, image, name, age, sex, include_gradcam, include_shap=False):
        if name in ["M2", "M4"] and sex not in ["F", "M"]:
            raise ValueError("Recorded sex required.")
        if include_shap and name in ["M1", "M3"]:
            raise ValueError("Demographic SHAP is available for M2 and M4 only.")
        return {"model": name, "protocol": "60_30_10", "positive_score": 0.6}


def png(size=(224, 224)):
    buffer = io.BytesIO()
    Image.new("RGB", size).save(buffer, format="PNG")
    return buffer.getvalue()


class APITests(unittest.TestCase):
    def setUp(self):
        app.dependency_overrides[get_service] = lambda: FakeService()
        self.client = TestClient(app)
    def tearDown(self):
        app.dependency_overrides.clear()
        self.client.close()
    def post(self, payload=None, **data):
        return self.client.post("/predict", data=data,
            files={"image": ("sample.png", png() if payload is None else payload, "image/png")})
    def test_model_selection(self):
        for name in ["M1", "M2", "M3", "M4"]:
            response = self.post(model_name=name, age="49", sex="F")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["model"], name)
    def test_unknown_model(self):
        self.assertEqual(self.post(model_name="M9").status_code, 422)
    def test_wrong_size(self):
        self.assertEqual(self.post(png((32, 32)), model_name="M1").status_code, 422)
    def test_unreadable(self):
        self.assertEqual(self.post(b"invalid", model_name="M1").status_code, 422)
    def test_missing_sex(self):
        self.assertEqual(self.post(model_name="M2").status_code, 422)
    def test_image_only_needs_no_demographics(self):
        self.assertEqual(self.post(model_name="M1").status_code, 200)
    def test_home(self):
        self.assertEqual(self.client.get("/").status_code, 200)
    def test_image_only_shap_rejected(self):
        self.assertEqual(self.post(model_name="M1", include_shap="true").status_code, 422)
    def test_combined_explanation_request(self):
        self.assertEqual(self.post(model_name="M2", age="49", sex="F",
                                   include_gradcam="true", include_shap="true").status_code, 200)
    def test_oversized_upload(self):
        self.assertEqual(self.post(b"x" * (8 * 1024 * 1024 + 1), model_name="M1").status_code, 413)
    def test_jpeg_rejected(self):
        buffer = io.BytesIO()
        Image.new("RGB", (224, 224)).save(buffer, format="JPEG")
        self.assertEqual(self.post(buffer.getvalue(), model_name="M1").status_code, 422)


if __name__ == "__main__":
    unittest.main()

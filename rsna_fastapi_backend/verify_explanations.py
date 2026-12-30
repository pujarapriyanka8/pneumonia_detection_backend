"""Real-weight verification. Run after exporting the training background."""
import json
from pathlib import Path
import numpy as np
import shap
import torch
from fastapi.testclient import TestClient
from PIL import Image
from app.inference import InferenceService
from app.main import app, get_service

root = Path(__file__).resolve().parent
case = json.loads((root / 'samples' / 'validation_case.json').read_text())
service = InferenceService(root / 'models')
image = Image.open(root / 'samples' / 'validation_case.png').convert('RGB')
rows = []
for name in ['M2', 'M4']:
    result = service.predict(image, name, case['age'], case['sex'], True, True)
    plain = service.predict(image, name, case['age'], case['sex'], False, False)
    assert abs(result['positive_score'] - plain['positive_score']) <= 1e-5
    assert result['predicted_target'] == plain['predicted_target']
    explanation = result['demographic_shap']
    assert explanation['additivity_error'] <= 1e-5
    model, _ = service.load_model(name)
    tensor = service.transform(image).unsqueeze(0)
    demographics, _ = service.demographics(case['age'], case['sex'])
    with torch.inference_mode():
        embedding = model.image_model(tensor)
    def evaluate(values):
        values = np.asarray(values, dtype=np.float32)
        with torch.inference_mode():
            demo = model.demographic_branch(torch.from_numpy(values))
            return model.classifier(torch.cat([embedding.expand(len(values), -1), demo], 1)).reshape(-1).numpy().astype(float)
    reference = shap.ExactExplainer(evaluate, service.shap_background)(demographics.numpy())
    np.testing.assert_allclose(np.asarray(reference.values).reshape(-1),
                               explanation['values'], atol=1e-5, rtol=0)
    np.testing.assert_allclose(np.asarray(reference.base_values).reshape(-1)[0],
                               explanation['base_value'], atol=1e-5, rtol=0)
    for missing_age in [None, 150.0]:
        missing = service.predict(image, name, missing_age, case['sex'], False, True)
        assert missing['age_imputed'] is True
        assert missing['demographic_shap']['additivity_error'] <= 1e-5
    for bad_age, bad_sex in [(float('nan'), 'F'), (float('inf'), 'M'), (40.0, None), (40.0, 'unknown')]:
        try:
            service.predict(image, name, bad_age, bad_sex)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid demographic input was accepted.')
    rows.append({'model': name, 'score_unchanged_with_explanations': True,
                 'matches_shap_ExactExplainer': True,
                 'additivity_error': explanation['additivity_error'],
                 'age_imputation_checked': True, 'invalid_inputs_rejected': True})
    print(name + ': real-weight SHAP reference parity, additivity and prediction consistency passed.')
app.dependency_overrides[get_service] = lambda: service
try:
    with TestClient(app) as client:
        with (root / 'samples/validation_case.png').open('rb') as stream:
            response = client.post('/predict', data={
                'model_name': 'M4', 'age': str(case['age']), 'sex': case['sex'],
                'include_gradcam': 'true', 'include_shap': 'true',
            }, files={'image': ('validation_case.png', stream, 'image/png')})
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload['gradcam_overlay_base64']
        assert payload['demographic_shap']['additivity_error'] <= 1e-5
        assert abs(payload['positive_score'] - case['expected']['M4']['score']) <= 1e-4
        assert payload['predicted_target'] == case['expected']['M4']['prediction']
        print('Real-weight multipart API request with both explanation outputs: passed.')
finally:
    app.dependency_overrides.clear()
report = root / 'verification_explanations.json'
report.write_text(json.dumps({'cases_per_model': 1, 'protocol': '60_30_10', 'seed': 42,
                              'checks': rows, 'real_weight_api_check': 'passed',
                              'scope': 'Functional checks; not clinical or explanation validity.'}, indent=2))

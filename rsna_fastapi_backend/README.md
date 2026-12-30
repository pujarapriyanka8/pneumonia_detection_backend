# Opacity Research — FastAPI backend

Original notebook inference source for M1–M4, seed 42, 60/30/10. The source archive does NOT contain trained weights, demographic background or sample image. No retraining is required. Use the actual completed Colab export. No dummy predictions are served by the API.

## Windows / VS Code

1. Extract this ZIP. Open the inner `rsna_fastapi` folder in VS Code. Install Python 3.11 if absent.
2. Import original assets using either:
   - Copy all six files from the original completed ZIP's `rsna_fastapi/models` folder into this project's `models` folder. Copy the original validation PNG and JSON into `samples` for verification.
   - Or run `py -3.11 import_assets.py "C:\path\to\RSNA_Research_App_Complete.zip"` (use your actual downloaded ZIP path). This checks hashes and copies original assets without overwriting different existing files. If the completed ZIP is missing, rerun ONLY the last app builder cell in Dissertation_Final (1).ipynb, not training.
3. In VS Code PowerShell: `cmd /c setup_windows.cmd`.
4. Run `cmd /c verify_windows.cmd` with the original validation sample to check real model parity and explanations. Stop on failure and investigate.
5. Run `cmd /c run_windows.cmd` and leave the terminal open.
6. Swagger: http://127.0.0.1:8000/docs ; API health: http://127.0.0.1:8000/health ; JSON status: http://127.0.0.1:8000/

The health endpoint can run without weights but does not establish inference readiness. Missing required model files cause an HTTP 503. Model weights are never downloaded from third-party sources. Setup uses CPU PyTorch and installs package ranges; it is not an exact environment lock.

## Flutter integration

Do not put /docs in Flutter. Configure a base URL and send multipart POST to /predict.

| Target | Base URL |
|---|---|
| Windows desktop | http://127.0.0.1:8000 |
| Android emulator (Android Studio) | http://10.0.2.2:8000 |
| Android device with USB debugging + adb reverse | http://127.0.0.1:8000 |

For USB: connect the phone, authorize USB debugging, run `adb devices` then `adb reverse tcp:8000 tcp:8000`. Android debug build must allow local cleartext HTTP and declare Internet permission. Run the API with the normal localhost script. Do not expose the unauthenticated API publicly. For an optional private trusted LAN demo only, `run_mobile_server.cmd` binds to all network interfaces; configure the private-network firewall appropriately and use the laptop's LAN IP. Prefer USB reverse.

POST /predict multipart: image (prepared PNG, exactly 224×224, max 8 MB), model_name M1/M2/M3/M4, age optional numeric, sex F/M required for combined models, include_gradcam true/false, include_shap true/false (M2/M4 only).

Response: positive_score, threshold, predicted_target, classification, model, protocol, seed, age_imputed, gradcam_overlay_base64, demographic_shap, note. Grad-CAM image is base64 PNG, SHAP contributions are logit units. No clinical diagnosis, no calibrated risk. No camera photographs or raw DICOM accepted.

Use the saved validation image and its actual matching metadata for testing. This ZIP retains the original inference and SHAP computations, original tests and original verification scripts from the notebook. Health/missing-file handling and Windows setup scripts were adjusted for this standalone localhost package. The root returns JSON; Flutter and the HTML upload form are not included. Swagger remains available.

## Evidence boundaries

The tests use a fake inference service only inside the test suite. Real-weight verification requires the original exports and sample. Do not report a successful inference or deployment merely from Swagger opening. The mobile prototype remains a research demonstration, not a clinical tool.

## Source repository

This is the backend-only source repository. Keep `models/` trained weights, actual metadata, SHAP background, validation samples, and logs local. The included .gitignore excludes these assets. Before committing, inspect `git status --short` and `git check-ignore models/M1_weights.pt models/demographic_background.json samples/validation_case.png`. The repository does not include a dataset, pretrained files, or a live hosted endpoint. Provide access to research artefacts separately only under appropriate dataset and university permissions.

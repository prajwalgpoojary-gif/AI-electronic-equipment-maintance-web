# Sentinel — AI Predictive Maintenance Website

Responsive dark-theme browser website with a Python Flask backend.

## Features
- Responsive browser dashboard
- Temperature, vibration, voltage and operating-hour sliders
- Random Forest classification and Isolation Forest anomaly detection
- Feature-importance chart and session history

## Run locally
Python 3.10+:
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000.

## Deploy using GitHub + Render
1. Upload the CONTENTS of this folder to the root of your GitHub repository.
2. Confirm app.py, requirements.txt and Procfile are at repository root.
3. Sign in at https://render.com using GitHub.
4. Select New + -> Web Service and connect your repository.
5. Use build command `pip install -r requirements.txt` and start command `gunicorn app:app`.
6. Deploy and open the generated onrender.com URL.

## Limitations
Models train on synthetic demonstration data. The risk score is not a calibrated real-world failure probability. An anomaly is not proof of a fault. Replace synthetic data with authorised labelled data and validate before practical use. Chart.js and Google Fonts load from CDNs, so those visual assets require internet access.

from flask import Flask, render_template, request, jsonify
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)
FEATURES = ["temperature", "vibration", "voltage", "hours"]

def train_models():
    rng = np.random.default_rng(42)
    n = 5000
    X = pd.DataFrame({
        "temperature": rng.normal(48, 12, n).clip(15, 105),
        "vibration": rng.normal(2, 1, n).clip(0, 9),
        "voltage": rng.normal(12, .8, n).clip(8, 16),
        "hours": rng.uniform(0, 10000, n)
    })
    signals = ((X.temperature > 75).astype(int) +
               (X.vibration > 4.5).astype(int) +
               ((X.voltage < 10.5) | (X.voltage > 13.5)).astype(int) +
               (X.hours > 8000).astype(int))
    y = (signals >= 2).astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=42, stratify=y)
    rf = RandomForestClassifier(n_estimators=160, max_depth=8, random_state=42, class_weight="balanced")
    rf.fit(Xtr, ytr)
    accuracy = accuracy_score(yte, rf.predict(Xte))
    scaler = StandardScaler().fit(X)
    iso = IsolationForest(contamination=.08, random_state=42).fit(scaler.transform(X))
    return rf, iso, scaler, accuracy

rf, iso, scaler, accuracy = train_models()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/health")
def health():
    return jsonify(status="online", model="loaded")

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        p = request.get_json(force=True)
        vals = {k: float(p[k]) for k in FEATURES}
        limits = {"temperature": (0,150), "vibration": (0,20), "voltage": (0,30), "hours": (0,50000)}
        for k,(lo,hi) in limits.items():
            if not lo <= vals[k] <= hi:
                raise ValueError(f"{k} must be between {lo} and {hi}.")
        row = pd.DataFrame([vals], columns=FEATURES)
        risk = float(rf.predict_proba(row)[0][1])
        flagged = bool(rf.predict(row)[0])
        anomaly = bool(iso.predict(scaler.transform(row))[0] == -1)
        warn = flagged or anomaly
        return jsonify(
            status="INSPECTION ADVISED" if warn else "WITHIN EXPECTED RANGE",
            level="warning" if warn else "normal",
            message=("Elevated risk or unusual pattern detected. Arrange a qualified human inspection."
                     if warn else "No elevated risk identified in this simulated example."),
            risk_score=round(risk*100,1), anomaly=anomaly,
            model_accuracy=round(accuracy*100,1),
            feature_importance={k:round(float(v)*100,1) for k,v in zip(FEATURES,rf.feature_importances_)}
        )
    except (KeyError, TypeError, ValueError) as e:
        return jsonify(error=str(e)), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

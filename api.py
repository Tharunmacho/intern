from flask import Flask, request, jsonify
import joblib
import pandas as pd
import os

ART_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
MODEL_PATH = os.path.join(ART_DIR, "model_pipeline.joblib")
SCHEMA_PATH = os.path.join(ART_DIR, "schema.joblib")

app = Flask(__name__)

model = joblib.load(MODEL_PATH)
schema = joblib.load(SCHEMA_PATH)

FEATURE_NUM = schema["feature_cols_num"]
FEATURE_CAT = schema["feature_cols_cat"]

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True)
    if isinstance(payload, dict):
        records = payload.get("records", [])
    else:
        records = payload
    if not records:
        return jsonify({"error": "No records provided"}), 400
    df = pd.DataFrame(records)
    expected_cols = FEATURE_NUM + FEATURE_CAT
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        return jsonify({"error": f"Missing feature columns: {missing}"}), 400
    proba = model.predict_proba(df[expected_cols])[:, 1]
    preds = (proba >= 0.5).astype(int).tolist()
    return jsonify({"predictions": preds, "probabilities": proba.tolist()})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), debug=False)

from flask import Flask, request, jsonify, render_template_string
import joblib
import pandas as pd

app = Flask(__name__)
model = joblib.load("model.joblib")
FEATURE_NAMES = ["feature_1", "feature_2"]

HTML_PAGE = """<!doctype html>
<html>
<head><title>ML Flask Predictor</title></head>
<body style="font-family: Arial, sans-serif; max-width: 520px; margin: 40px auto;">
  <h2>ML Model Prediction</h2>
  <form method="post">
    <label>Feature 1: <input type="number" step="any" name="feature_1" value="1.4" required></label><br><br>
    <label>Feature 2: <input type="number" step="any" name="feature_2" value="0.7" required></label><br><br>
    <button type="submit">Predict</button>
  </form>
  {% if result is not none %}
    <h3>Prediction: {{ result }} (Confidence: {{ confidence }})</h3>
  {% endif %}
</body>
</html>"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    confidence = None
    if request.method == "POST":
        f1 = float(request.form["feature_1"])
        f2 = float(request.form["feature_2"])
        df = pd.DataFrame([[f1, f2]], columns=FEATURE_NAMES)
        result = int(model.predict(df)[0])
        confidence = round(float(model.predict_proba(df)[0].max()), 4)
    return render_template_string(HTML_PAGE, result=result, confidence=confidence)

@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    features = payload.get("features")

    if not features or not isinstance(features, list) or len(features) != len(FEATURE_NAMES):
        return jsonify({
            "error": f"Send JSON like {{\"features\": [1.4, 0.7]}} with {len(FEATURE_NAMES)} values"
        }), 400

    df = pd.DataFrame([features], columns=FEATURE_NAMES)
    prediction = int(model.predict(df)[0])
    probability = float(model.predict_proba(df)[0].max())

    return jsonify({
        "prediction": prediction,
        "confidence": round(probability, 4)
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)

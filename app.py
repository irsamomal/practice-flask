import json
import numpy as np
import torch
from flask import Flask, request, jsonify, render_template_string
from model_def import CNNBiLSTM, encode_pp_sequences

app = Flask(__name__)

with open("meta.json", "r", encoding="utf-8") as f:
    META = json.load(f)

SEQ_LEN = int(META.get("seq_len", 351))
IN_CHANNELS = int(META.get("in_channels", 3))
NUM_CLASSES = int(META.get("num_classes", 2))
CONV_CHANNELS = int(META.get("conv_channels", 64))
LSTM_HIDDEN = int(META.get("lstm_hidden", 64))
DROPOUT = float(META.get("dropout", 0.3))

DEVICE = torch.device("cpu")


def load_model():
    model = CNNBiLSTM(
        in_channels=IN_CHANNELS,
        conv_channels=CONV_CHANNELS,
        lstm_hidden=LSTM_HIDDEN,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT,
    ).to(DEVICE)
    checkpoint = torch.load("cnn_bilstm_pp.pt", map_location=DEVICE)
    state_dict = (
        checkpoint["state_dict"]
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


model = load_model()


def run_inference(seq: str):
    clean = "".join(seq.strip().upper().split())
    if len(clean) != SEQ_LEN:
        raise ValueError(f"Sequence length must be exactly {SEQ_LEN} bp (got {len(clean)}).")

    arr = encode_pp_sequences([clean], seq_len=SEQ_LEN)  # shape: (1, 3, 351)
    x = torch.from_numpy(arr).to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1)[0]
        pred = int(torch.argmax(probs).item())
        confidence = round(float(probs[pred].item()), 4)
    return pred, confidence


HTML_PAGE = """<!doctype html>
<html>
<head><title>Promoter CNN-BiLSTM Predictor</title></head>
<body style="font-family: Arial, sans-serif; max-width: 640px; margin: 40px auto;">
  <h2>Human Promoter Prediction (CNN-BiLSTM PP)</h2>
  <form method="post">
    <label>DNA Sequence ({{ seq_len }} bp):<br>
      <textarea name="sequence" rows="6" style="width: 100%;" required>{{ sequence or '' }}</textarea>
    </label><br><br>
    <button type="submit">Predict</button>
  </form>
  {% if error %}
    <p style="color: #b00020;"><strong>Error:</strong> {{ error }}</p>
  {% endif %}
  {% if result is not none %}
    <h3>Prediction: {{ result }} (Confidence: {{ confidence }})</h3>
  {% endif %}
</body>
</html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    confidence = None
    error = None
    sequence = ""
    if request.method == "POST":
        sequence = request.form.get("sequence", "")
        try:
            result, confidence = run_inference(sequence)
        except ValueError as exc:
            error = str(exc)
    return render_template_string(
        HTML_PAGE,
        seq_len=SEQ_LEN,
        sequence=sequence,
        result=result,
        confidence=confidence,
        error=error,
    )


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    sequence = payload.get("sequence", "")
    if not isinstance(sequence, str) or not sequence.strip():
        return jsonify({"error": f'Send JSON like {{"sequence": "<{SEQ_LEN} bp DNA>"}}'}), 400

    try:
        pred, confidence = run_inference(sequence)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify({
        "prediction": pred,
        "confidence": confidence,
        "seq_len": SEQ_LEN,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)

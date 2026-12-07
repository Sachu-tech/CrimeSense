"""
=============================================================================
CrimeSense: AI-Powered Crime Complaint Intelligence System Using NLP
=============================================================================
Module  : Priority Prediction — Inference Script (v3)
Model   : Fine-tuned bert-base-uncased (3-class: high / medium / low)

Changes vs v2:
  • FIXED threshold logic to exactly match predict_with_thresholds() in
    train_priority_v4.py. v2 zeroed out sub-threshold classes then took
    argmax of the remainder — this is the same bug the training script's
    v3 header describes fixing on the training side, but v2's inference
    script never got the matching fix. Since THRESHOLDS in
    prediction_config.json were tuned specifically against the training
    script's decision rule (clear threshold -> argmax among clearers;
    none clear -> argmax over raw probs), using a different rule here
    silently produces different predictions than the ones the thresholds
    were optimized for.
=============================================================================
"""

import json
import pickle
import sys

import numpy as np
import torch
import torch.nn.functional as F
from transformers import BertTokenizerFast, BertForSequenceClassification

# ─────────────────────────────────────────────────────────────────────────────
# 1.  PATHS  (must match what was used in train_priority_v4.py)
# ─────────────────────────────────────────────────────────────────────────────
MODEL_DIR          = "/home/sachu/Desktop/projects/crimesense/models/priority_classifier"
LABEL_ENCODER_PATH = f"{MODEL_DIR}/label_encoder.pkl"
CONFIG_PATH        = f"{MODEL_DIR}/prediction_config.json"

# ─────────────────────────────────────────────────────────────────────────────
# 2.  LOAD ARTEFACTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("   CrimeSense — Priority Prediction  (v3)")
print("=" * 60)

print("[INFO]  Loading prediction config …")
with open(CONFIG_PATH) as f:
    pred_config = json.load(f)

MAX_LENGTH = pred_config["max_length"]
CLASSES    = pred_config["classes"]          # e.g. ['high', 'low', 'medium']
THRESHOLDS = np.array(pred_config.get(
    "thresholds",
    [1.0 / len(CLASSES)] * len(CLASSES)      # fallback: uniform threshold
))

print("[INFO]  Loading label encoder …")
with open(LABEL_ENCODER_PATH, "rb") as f:
    le = pickle.load(f)

print("[INFO]  Loading tokenizer …")
tokenizer = BertTokenizerFast.from_pretrained(MODEL_DIR)

print("[INFO]  Loading fine-tuned BERT model …")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = BertForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(DEVICE)
model.eval()

print(f"[INFO]  Model loaded on : {DEVICE}")
print(f"[INFO]  Priority classes: {CLASSES}")
print(f"[INFO]  Thresholds      : { {CLASSES[i]: round(float(THRESHOLDS[i]), 2) for i in range(len(CLASSES))} }")

# ─────────────────────────────────────────────────────────────────────────────
# 3.  INFERENCE FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def predict_with_thresholds(probs: np.ndarray, thresh: np.ndarray) -> int:
    """
    Must stay identical to predict_with_thresholds() in train_priority_v4.py:
    consider only classes whose probability clears their threshold; if at
    least one clears, predict the highest-prob class among those; if NONE
    clear, fall back to plain argmax over raw probabilities.
    """
    clears = probs >= thresh
    if clears.any():
        masked = np.where(clears, probs, -1.0)
        return int(np.argmax(masked))
    return int(np.argmax(probs))


def predict_priority(complaint: str) -> dict:
    """
    Returns a dict with:
      priority   – predicted class label (str)
      confidence – probability of the predicted class (float)
      scores     – dict of {class: probability} for all classes
    """
    if not complaint.strip():
        return {"priority": "unknown", "confidence": 0.0, "scores": {}}

    encoding = tokenizer(
        complaint,
        truncation     = True,
        padding        = "max_length",
        max_length     = MAX_LENGTH,
        return_tensors = "pt",
    )
    encoding = {k: v.to(DEVICE) for k, v in encoding.items()}

    with torch.no_grad():
        logits = model(**encoding).logits          # shape: (1, num_classes)

    probs = F.softmax(logits, dim=-1).cpu().numpy()[0]  # shape: (num_classes,)

    pred_idx = predict_with_thresholds(probs, THRESHOLDS)

    scores = {CLASSES[i]: round(float(probs[i]), 4) for i in range(len(CLASSES))}

    return {
        "priority"  : CLASSES[pred_idx],
        "confidence": round(float(probs[pred_idx]), 4),
        "scores"    : scores,
    }

# ─────────────────────────────────────────────────────────────────────────────
# 4.  CONFIDENCE BAR HELPER
# ─────────────────────────────────────────────────────────────────────────────

def _bar(prob: float, width: int = 20) -> str:
    filled = round(prob * width)
    return "█" * filled + "░" * (width - filled)


def display_result(result: dict) -> None:
    priority   = result["priority"].upper()
    confidence = result["confidence"]
    scores     = result["scores"]

    colour = {"HIGH": "\033[91m", "MEDIUM": "\033[93m", "LOW": "\033[92m"}.get(priority, "")
    reset  = "\033[0m"

    print()
    print(f"  ┌{'─' * 45}┐")
    print(f"  │  Predicted Priority : {colour}{priority:<6}{reset}  "
          f"({confidence * 100:.1f}% confidence)  │")
    print(f"  ├{'─' * 45}┤")
    for cls, prob in sorted(scores.items(), key=lambda x: -x[1]):
        bar = _bar(prob)
        print(f"  │  {cls:<6}  {bar}  {prob * 100:5.1f}%  │")
    print(f"  └{'─' * 45}┘")
    print()

# ─────────────────────────────────────────────────────────────────────────────
# 5.  INTERACTIVE LOOP
# ─────────────────────────────────────────────────────────────────────────────
print("\nType a crime complaint and press Enter to get its priority.")
print("Type 'quit' or 'exit' to stop.\n")

try:
    while True:
        try:
            complaint = input("Complaint: ").strip()
        except EOFError:
            break

        if not complaint:
            print("  [!] Please enter a complaint.\n")
            continue

        if complaint.lower() in {"quit", "exit"}:
            print("\n  Goodbye!\n")
            break

        result = predict_priority(complaint)
        display_result(result)

except KeyboardInterrupt:
    print("\n\n  Interrupted. Goodbye!\n")
    sys.exit(0)
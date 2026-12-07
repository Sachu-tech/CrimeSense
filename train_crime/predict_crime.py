"""
=============================================================================
CrimeSense: AI-Powered Crime Complaint Intelligence System Using NLP
=============================================================================
Script  : predict_category.py
Purpose : Load the saved BERT model and predict the crime category for a
          new complaint entered by the user at the terminal.
Usage   : python predict_category.py
=============================================================================
"""

import os
import json
import pickle

import torch
from transformers import BertTokenizer, BertForSequenceClassification

# ---------------------------------------------------------------------------
# 1.  Configuration
# ---------------------------------------------------------------------------
MODEL_DIR = "/home/sachu/Desktop/projects/crimesense/models/crime_classifier"

# ---------------------------------------------------------------------------
# 2.  Device
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# 3.  Load artefacts
# ---------------------------------------------------------------------------
def load_artefacts(model_dir: str):
    """
    Load the tokenizer, model, label encoder, and prediction config
    from the directory produced by train_category.py.
    """
    print("[CrimeSense]  Loading model artefacts …")

    # --- prediction config (max_seq_len, label list, etc.) ---
    config_path = os.path.join(model_dir, "predict_config.json")
    with open(config_path, "r") as f:
        pred_cfg = json.load(f)

    max_seq_len = pred_cfg["max_seq_len"]
    print(f"  Max sequence length : {max_seq_len}")

    # --- tokenizer ---
    tokenizer = BertTokenizer.from_pretrained(model_dir)
    print("  Tokenizer loaded.")

    # --- model ---
    model = BertForSequenceClassification.from_pretrained(model_dir)
    model.to(DEVICE)
    model.eval()                # switch to inference mode
    print(f"  Model loaded  ({DEVICE}).")

    # --- label encoder ---
    le_path = os.path.join(model_dir, "label_encoder.pkl")
    with open(le_path, "rb") as f:
        label_encoder = pickle.load(f)
    print(f"  LabelEncoder loaded  ({len(label_encoder.classes_)} classes).")

    return tokenizer, model, label_encoder, max_seq_len


# ---------------------------------------------------------------------------
# 4.  Prediction function
# ---------------------------------------------------------------------------
def predict_category(
    complaint: str,
    tokenizer: BertTokenizer,
    model: BertForSequenceClassification,
    label_encoder,
    max_seq_len: int,
) -> tuple[str, float]:
    """
    Tokenise a single complaint string, run a forward pass through BERT,
    and return the predicted crime category together with its confidence.

    Parameters
    ----------
    complaint   : raw complaint text from the user
    tokenizer   : loaded BertTokenizer
    model       : fine-tuned BertForSequenceClassification (in eval mode)
    label_encoder : fitted sklearn LabelEncoder
    max_seq_len : maximum token length used during training

    Returns
    -------
    (category_label, confidence_percentage)
    """
    # Tokenise
    encoding = tokenizer(
        complaint,
        max_length     = max_seq_len,
        padding        = "max_length",
        truncation     = True,
        return_tensors = "pt",
    )

    input_ids      = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)

    # Forward pass (no gradient needed for inference)
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits  = outputs.logits                        # shape: (1, num_classes)

    # Softmax → probabilities
    probs      = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
    pred_idx   = int(probs.argmax())
    confidence = float(probs[pred_idx]) * 100.0

    # Decode the integer index back to the original category string
    category = label_encoder.inverse_transform([pred_idx])[0]

    return category, confidence


# ---------------------------------------------------------------------------
# 5.  Interactive command-line interface
# ---------------------------------------------------------------------------
def main():
    print("\n" + "=" * 65)
    print("  CrimeSense — Crime Category Predictor")
    print("=" * 65)

    # Load everything once
    tokenizer, model, label_encoder, max_seq_len = load_artefacts(MODEL_DIR)

    print("\n[Ready]  Type a complaint below.  Enter 'quit' or 'exit' to stop.\n")
    print("-" * 65)

    while True:
        # Prompt user
        complaint = input("\nEnter complaint: ").strip()

        # Exit condition
        if complaint.lower() in {"quit", "exit", "q"}:
            print("\n[CrimeSense]  Goodbye!\n")
            break

        # Skip empty input
        if not complaint:
            print("  ⚠  Please enter a non-empty complaint.")
            continue

        # Predict
        category, confidence = predict_category(
            complaint, tokenizer, model, label_encoder, max_seq_len
        )

        print(f"\n  Predicted Category : {category}")
        print(f"  Confidence         : {confidence:.2f}%")
        print("-" * 65)


if __name__ == "__main__":
    main()

"""
CrimeSense — AI Crime Complaint Intelligence Pipeline
Adds category and priority confidence scores plus a manual-review flag.
"""

import os
import json
import pickle
import sys

import numpy as np
import torch
import torch.nn.functional as F
from transformers import (
    BertTokenizer,
    BertTokenizerFast,
    BertForSequenceClassification,
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
)

# Model directories
CATEGORY_MODEL_DIR = "/home/sachu/Desktop/projects/crimesense/models/crime_classifier"
PRIORITY_MODEL_DIR = "/home/sachu/Desktop/projects/crimesense/models/priority_classifier"
SUMMARY_MODEL_DIR = "/home/sachu/Desktop/projects/crimesense/models/bart_summarizer/final_model"

SUMMARY_PROMPT_TEMPLATE = (
    "Generate a one-sentence factual summary of the following crime complaint.\n"
    "Complaint:\n{complaint}\n"
    "Summary:"
)

EXIT_COMMANDS = {"exit", "quit", "q"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initial review thresholds only.
# Validate these against a labeled test set before production use.
CATEGORY_REVIEW_THRESHOLD = 70.0
PRIORITY_REVIEW_THRESHOLD = 0.70


def load_category_model(model_dir):
    print("[CrimeSense] Loading category model...")

    with open(os.path.join(model_dir, "predict_config.json")) as f:
        config = json.load(f)

    tokenizer = BertTokenizer.from_pretrained(model_dir)
    model = BertForSequenceClassification.from_pretrained(model_dir)
    model.to(DEVICE)
    model.eval()

    with open(os.path.join(model_dir, "label_encoder.pkl"), "rb") as f:
        label_encoder = pickle.load(f)

    return {
        "tokenizer": tokenizer,
        "model": model,
        "label_encoder": label_encoder,
        "max_seq_len": config["max_seq_len"],
    }


def load_priority_model(model_dir):
    print("[CrimeSense] Loading priority model...")

    with open(os.path.join(model_dir, "prediction_config.json")) as f:
        config = json.load(f)

    with open(os.path.join(model_dir, "label_encoder.pkl"), "rb") as f:
        label_encoder = pickle.load(f)

    tokenizer = BertTokenizerFast.from_pretrained(model_dir)
    model = BertForSequenceClassification.from_pretrained(model_dir)
    model.to(DEVICE)
    model.eval()

    # Prefer the saved label encoder's class order for interpreting logits.
    classes = list(label_encoder.classes_)

    if len(classes) != model.config.num_labels:
        raise ValueError(
            "Priority class count does not match the model's output labels."
        )

    return {
        "tokenizer": tokenizer,
        "model": model,
        "label_encoder": label_encoder,
        "max_length": config["max_length"],
        "classes": classes,
    }


def load_summary_model(model_dir):
    print("[CrimeSense] Loading summary model...")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
    model.to(DEVICE)
    model.eval()

    return {"tokenizer": tokenizer, "model": model}


# Load models once
cat_ctx = load_category_model(CATEGORY_MODEL_DIR)
pri_ctx = load_priority_model(PRIORITY_MODEL_DIR)
sum_ctx = load_summary_model(SUMMARY_MODEL_DIR)


def predict_category(complaint, cat_ctx):
    encoding = cat_ctx["tokenizer"](
        complaint,
        max_length=cat_ctx["max_seq_len"],
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    encoding = {key: value.to(DEVICE) for key, value in encoding.items()}

    with torch.no_grad():
        logits = cat_ctx["model"](**encoding).logits

    probabilities = torch.softmax(logits, dim=-1)[0]
    pred_idx = int(torch.argmax(probabilities).item())

    category = cat_ctx["label_encoder"].inverse_transform([pred_idx])[0]
    confidence = float(probabilities[pred_idx].item())

    return category, confidence


def predict_priority(complaint, pri_ctx):
    if not complaint.strip():
        return {
            "priority": "unknown",
            "confidence": 0.0,
            "scores": {},
        }

    encoding = pri_ctx["tokenizer"](
        complaint,
        truncation=True,
        padding="max_length",
        max_length=pri_ctx["max_length"],
        return_tensors="pt",
    )
    encoding = {key: value.to(DEVICE) for key, value in encoding.items()}

    with torch.no_grad():
        logits = pri_ctx["model"](**encoding).logits

    probabilities = F.softmax(logits, dim=-1)[0]
    pred_idx = int(torch.argmax(probabilities).item())

    return {
        "priority": str(pri_ctx["classes"][pred_idx]),
        "confidence": float(probabilities[pred_idx].item()),
        "scores": {
            str(pri_ctx["classes"][i]): round(
                float(probabilities[i].item()), 4
            )
            for i in range(len(pri_ctx["classes"]))
        },
    }


def summarize_complaint(
    complaint,
    sum_ctx,
    max_input_length=512,
    max_target_length=64,
):
    prompt = SUMMARY_PROMPT_TEMPLATE.format(complaint=complaint.strip())

    inputs = sum_ctx["tokenizer"](
        prompt,
        return_tensors="pt",
        max_length=max_input_length,
        truncation=True,
    ).to(DEVICE)

    with torch.no_grad():
        output_ids = sum_ctx["model"].generate(
            **inputs,
            max_length=max_target_length,
            num_beams=4,
            early_stopping=True,
        )

    return sum_ctx["tokenizer"].decode(
        output_ids[0], skip_special_tokens=True
    ).strip()


def run_pipeline(complaint):
    """Return predictions, confidence scores and review flags."""

    if not isinstance(complaint, str) or not complaint.strip():
        raise ValueError("Complaint text cannot be empty.")

    category, category_confidence = predict_category(complaint, cat_ctx)
    priority_result = predict_priority(complaint, pri_ctx)
    summary = summarize_complaint(complaint, sum_ctx)

    category_confidence_pct = round(category_confidence * 100, 2)
    priority_confidence_pct = round(
        priority_result["confidence"] * 100, 2
    )

    reasons = []

    if category_confidence_pct < CATEGORY_REVIEW_THRESHOLD:
        reasons.append("Low category confidence")

    if priority_result["confidence"] < PRIORITY_REVIEW_THRESHOLD:
        reasons.append("Low priority confidence")

    return {
        "category": category,
        "category_confidence": category_confidence_pct,
        "priority": priority_result["priority"],
        "priority_confidence": priority_confidence_pct,
        "priority_scores": priority_result["scores"],
        "summary": summary,
        "requires_manual_review": bool(reasons),
        "review_reasons": reasons,
        "verification_status": "Needs Review" if reasons else "Pending Review",
    }


def main():
    print("\nCrimeSense — Complaint Intelligence Pipeline")
    print(f"Device: {DEVICE}")
    print("Type 'exit' to stop.\n")

    try:
        while True:
            complaint = input("Enter complaint: ").strip()

            if complaint.lower() in EXIT_COMMANDS:
                print("CrimeSense stopped.")
                break

            if not complaint:
                print("Please enter a non-empty complaint.")
                continue

            try:
                result = run_pipeline(complaint)
                print(json.dumps(result, indent=2, ensure_ascii=False))
            except Exception as exc:
                print(f"Prediction failed: {exc}")

    except (KeyboardInterrupt, EOFError):
        print("\nCrimeSense stopped.")


if __name__ == "__main__":
    main()
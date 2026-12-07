"""
=============================================================================
CrimeSense: AI-Powered Crime Complaint Intelligence System Using NLP
=============================================================================
Script  : train_category.py
Purpose : Fine-tune BERT (bert-base-uncased) for Crime Category Classification
Input   : train.csv, test.csv  (columns: complaint, category, priority)
Output  : models/category_model/  (model + tokenizer + label_encoder + config)
Hardware: Optimised for NVIDIA GeForce RTX 2050 (4 GB VRAM)
=============================================================================
"""

# ---------------------------------------------------------------------------
# 0.  Standard-library & third-party imports
# ---------------------------------------------------------------------------
import os
import json
import pickle
import warnings

import numpy as np
import pandas as pd
import torch

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

from torch.utils.data import Dataset

from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1.  Global configuration
# ---------------------------------------------------------------------------
MODEL_NAME       = "bert-base-uncased"
MAX_SEQ_LEN      = 128
BATCH_SIZE       = 2          # safe for 4 GB VRAM
GRAD_ACCUM_STEPS = 4          # effective batch = 2 × 4 = 8
EPOCHS           = 5
LEARNING_RATE    = 2e-5
RANDOM_STATE     = 42
OUTPUT_DIR       = "/home/sachu/Desktop/crimesense/crimesense_min/models/crime_classifier"
TRAIN_CSV        = "/home/sachu/Desktop/projects/crimesense/crime_dataset/train.csv"
TEST_CSV         = "/home/sachu/Desktop/projects/crimesense/crime_dataset/test.csv"

# Fix random seeds for reproducibility
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

# ---------------------------------------------------------------------------
# 2.  Device detection
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_FP16 = torch.cuda.is_available()   # mixed precision only on GPU

print("=" * 65)
print("  CrimeSense — Crime Category Classifier  (BERT fine-tuning)")
print("=" * 65)
print(f"\n[Device]  Running on: {DEVICE}")
if torch.cuda.is_available():
    print(f"[Device]  GPU: {torch.cuda.get_device_name(0)}")
    print(f"[Device]  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print("[Device]  Mixed precision (fp16) : ENABLED")
else:
    print("[Device]  Mixed precision (fp16) : DISABLED  (no GPU found)")

# ---------------------------------------------------------------------------
# 3.  Dataset loading
# ---------------------------------------------------------------------------
print("\n[Step 1/6]  Loading datasets …")

train_df = pd.read_csv(TRAIN_CSV)
test_df  = pd.read_csv(TEST_CSV)

# Keep only the columns we need; ignore 'priority' entirely
REQUIRED_COLS = ["complaint", "category"]
for col in REQUIRED_COLS:
    assert col in train_df.columns, f"Column '{col}' missing in {TRAIN_CSV}"
    assert col in test_df.columns,  f"Column '{col}' missing in {TEST_CSV}"

train_df = train_df[REQUIRED_COLS].dropna().reset_index(drop=True)
test_df  = test_df[REQUIRED_COLS].dropna().reset_index(drop=True)

print(f"  Train samples : {len(train_df)}")
print(f"  Test  samples : {len(test_df)}")
print(f"  Categories    : {train_df['category'].nunique()}")

# ---------------------------------------------------------------------------
# 4.  Label encoding
# ---------------------------------------------------------------------------
print("\n[Step 2/6]  Encoding category labels …")

label_encoder = LabelEncoder()
label_encoder.fit(train_df["category"])             # fit on training set only

train_df["label"] = label_encoder.transform(train_df["category"])
test_df["label"]  = label_encoder.transform(test_df["category"])

NUM_LABELS = len(label_encoder.classes_)
print(f"  Number of classes : {NUM_LABELS}")
print(f"  Classes           : {list(label_encoder.classes_)}")

# ---------------------------------------------------------------------------
# 5.  Tokenizer
# ---------------------------------------------------------------------------
print(f"\n[Step 3/6]  Loading tokenizer  ({MODEL_NAME}) …")
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
print("  Tokenizer loaded successfully.")

# ---------------------------------------------------------------------------
# 6.  PyTorch Dataset
# ---------------------------------------------------------------------------
class CrimeDataset(Dataset):
    """
    Wraps a DataFrame and produces tokenised tensors for the Trainer.
    Only the 'complaint' column is used as input text.
    """

    def __init__(self, dataframe: pd.DataFrame, tokenizer: BertTokenizer, max_len: int):
        self.texts  = dataframe["complaint"].tolist()
        self.labels = dataframe["label"].tolist()
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        encoding = self.tokenizer(
            self.texts[idx],
            max_length     = self.max_len,
            padding        = "max_length",
            truncation     = True,
            return_tensors = "pt",
        )
        return {
            "input_ids"      : encoding["input_ids"].squeeze(0),
            "attention_mask" : encoding["attention_mask"].squeeze(0),
            "labels"         : torch.tensor(self.labels[idx], dtype=torch.long),
        }


train_dataset = CrimeDataset(train_df, tokenizer, MAX_SEQ_LEN)
test_dataset  = CrimeDataset(test_df,  tokenizer, MAX_SEQ_LEN)

print(f"\n  Train dataset size : {len(train_dataset)}")
print(f"  Test  dataset size : {len(test_dataset)}")

# ---------------------------------------------------------------------------
# 7.  Model
# ---------------------------------------------------------------------------
print(f"\n[Step 4/6]  Loading pre-trained model  ({MODEL_NAME}) …")

model = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels = NUM_LABELS,
)

# Gradient checkpointing saves GPU memory at the cost of a small speed hit
model.gradient_checkpointing_enable()
model.to(DEVICE)

print(f"  Model loaded successfully.")
print(f"  Trainable parameters : {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# ---------------------------------------------------------------------------
# 8.  Metrics function (called by Trainer at every evaluation)
# ---------------------------------------------------------------------------
def compute_metrics(eval_pred):
    """Return accuracy, precision, recall, and weighted F1."""
    logits, labels = eval_pred
    predictions    = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="weighted", zero_division=0
    )

    return {
        "accuracy"  : round(acc,       4),
        "precision" : round(precision, 4),
        "recall"    : round(recall,    4),
        "f1"        : round(f1,        4),
    }

# ---------------------------------------------------------------------------
# 9.  Training arguments
# ---------------------------------------------------------------------------
os.makedirs(OUTPUT_DIR, exist_ok=True)

training_args = TrainingArguments(
    output_dir                  = OUTPUT_DIR,

    # --- epoch / step control ---
    num_train_epochs            = EPOCHS,
    per_device_train_batch_size = BATCH_SIZE,
    per_device_eval_batch_size  = BATCH_SIZE,
    gradient_accumulation_steps = GRAD_ACCUM_STEPS,

    # --- optimiser ---
    learning_rate               = LEARNING_RATE,
    optim                       = "adamw_torch",   # AdamW, NOT Adafactor
    weight_decay                = 0.01,

    # --- evaluation & saving ---
    eval_strategy               = "epoch",         # evaluate after every epoch
    save_strategy               = "epoch",
    load_best_model_at_end      = True,
    metric_for_best_model       = "f1",
    greater_is_better           = True,

    # --- logging ---
    logging_dir                 = os.path.join(OUTPUT_DIR, "logs"),
    logging_strategy            = "epoch",         # one log line per epoch
    report_to                   = "none",          # disable W&B / MLflow

    # --- precision ---
    fp16                        = USE_FP16,

    # --- reproducibility ---
    seed                        = RANDOM_STATE,

    # --- misc ---
    dataloader_num_workers      = 0,               # safe on Windows & Linux
    save_total_limit            = 1,               # keep only best checkpoint
)

# ---------------------------------------------------------------------------
# 10.  Trainer
# ---------------------------------------------------------------------------
trainer = Trainer(
    model           = model,
    args            = training_args,
    train_dataset   = train_dataset,
    eval_dataset    = test_dataset,
    compute_metrics = compute_metrics,
    callbacks       = [EarlyStoppingCallback(early_stopping_patience=2)],
)

# ---------------------------------------------------------------------------
# 11.  Training
# ---------------------------------------------------------------------------
print("\n[Step 5/6]  Starting training …")
print(f"  Epochs              : {EPOCHS}")
print(f"  Batch size          : {BATCH_SIZE}  (+ {GRAD_ACCUM_STEPS}× gradient accumulation)")
print(f"  Effective batch     : {BATCH_SIZE * GRAD_ACCUM_STEPS}")
print(f"  Learning rate       : {LEARNING_RATE}")
print(f"  Early stopping      : patience = 2  (metric = validation F1)")
print("-" * 65)

train_result = trainer.train()

print("-" * 65)
print("\n  Training complete!")
print(f"  Total training time : {train_result.metrics.get('train_runtime', 0):.1f} s")
print(f"  Samples per second  : {train_result.metrics.get('train_samples_per_second', 0):.2f}")

# ---------------------------------------------------------------------------
# 12.  Final evaluation on test set
# ---------------------------------------------------------------------------
print("\n[Step 6/6]  Evaluating on test set …")
eval_metrics = trainer.evaluate(test_dataset)

print("\n  ── Evaluation Metrics ──────────────────────────────────────")
print(f"  Loss      : {eval_metrics.get('eval_loss',      'N/A'):.4f}")
print(f"  Accuracy  : {eval_metrics.get('eval_accuracy',  'N/A'):.4f}")
print(f"  Precision : {eval_metrics.get('eval_precision', 'N/A'):.4f}")
print(f"  Recall    : {eval_metrics.get('eval_recall',    'N/A'):.4f}")
print(f"  F1-Score  : {eval_metrics.get('eval_f1',        'N/A'):.4f}")

# ---------- Detailed classification report & confusion matrix ----------
# Get raw predictions for the full test set
print("\n  ── Detailed Classification Report ──────────────────────────")
pred_output  = trainer.predict(test_dataset)
y_pred       = np.argmax(pred_output.predictions, axis=-1)
y_true       = np.array([sample["labels"].item() for sample in test_dataset])
target_names = list(label_encoder.classes_)

print(classification_report(y_true, y_pred, target_names=target_names, zero_division=0))

print("\n  ── Confusion Matrix ─────────────────────────────────────────")
cm = confusion_matrix(y_true, y_pred)
cm_df = pd.DataFrame(cm, index=target_names, columns=target_names)
print(cm_df.to_string())

# ---------------------------------------------------------------------------
# 13.  Save model, tokenizer, label encoder, and config
# ---------------------------------------------------------------------------
print(f"\n[Saving]  Writing artefacts to  '{OUTPUT_DIR}/' …")

# 13a. Best model (Trainer already loaded best weights)
trainer.save_model(OUTPUT_DIR)
print("  ✔  Model saved.")

# 13b. Tokenizer
tokenizer.save_pretrained(OUTPUT_DIR)
print("  ✔  Tokenizer saved.")

# 13c. LabelEncoder
le_path = os.path.join(OUTPUT_DIR, "label_encoder.pkl")
with open(le_path, "wb") as f:
    pickle.dump(label_encoder, f)
print("  ✔  LabelEncoder saved  →  label_encoder.pkl")

# 13d. Prediction config (max_len, num_labels, class list)
config_path = os.path.join(OUTPUT_DIR, "predict_config.json")
predict_config = {
    "max_seq_len"  : MAX_SEQ_LEN,
    "num_labels"   : NUM_LABELS,
    "model_name"   : MODEL_NAME,
    "label_classes": list(label_encoder.classes_),
}
with open(config_path, "w") as f:
    json.dump(predict_config, f, indent=4)
print("  ✔  Prediction config saved  →  predict_config.json")

print("\n" + "=" * 65)
print("  All done!  Model artefacts are in:", OUTPUT_DIR)
print("  Run  predict_category.py  to classify new complaints.")
print("=" * 65)
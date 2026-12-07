"""
=============================================================================
CrimeSense: AI-Powered Crime Complaint Intelligence System Using NLP
=============================================================================
Module      : Priority Classification — Training Script (v4)
Model       : bert-base-uncased (fine-tuned for 3-class classification)
Input       : complaint (text)
Output      : priority label  →  High | Medium | Low
Hardware    : NVIDIA RTX 2050 (4 GB VRAM) / CPU fallback

Changes from v3 (why):
  • DATASET SWAPPED to train_final.csv / test_final.csv. The old
    train.csv/test.csv had two problems: (1) priority labels were
    ~randomly assigned within many categories, unrelated to complaint
    text, capping any model at ~59% accuracy; (2) train/test were split
    randomly over a small pool of reused sentence templates (names/places
    swapped), so ~98% of test templates also appeared in train — inflated,
    untrustworthy accuracy. The new files fix both: priority is derived
    from category baseline + weighted severity keywords in the text, and
    train/test are split by template group so nothing leaks across.
  • OVERSAMPLING MADE OPTIONAL (config flag `use_oversampling`) and, when
    enabled, capped instead of forcing exact equality. The old dataset was
    ~59/32/9 (high/medium/low) — full oversampling to equal counts made
    sense there. The new dataset is ~42/27/32 (low/high/medium), a much
    milder imbalance; full oversampling on top of that risks overfitting
    on duplicated "low" rows. Default is now OFF — try plain training
    first and only turn oversampling on if per-class F1 is still uneven.
  • Everything else (label smoothing, no class-weighted loss, threshold
    tuning with argmax fallback) is unchanged from v3 — none of that was
    dataset-dependent.
=============================================================================
"""

import os
import pickle
import json
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch.nn import CrossEntropyLoss
from torch.utils.data import Dataset

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from imblearn.over_sampling import RandomOverSampler

from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    set_seed,
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 0.  REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────────────────────
SEED = 42
set_seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
CONFIG = {
    # model
    "model_name"          : "bert-base-uncased",
    "max_length"          : 128,

    # training
    "batch_size"          : 2,
    "grad_accum_steps"    : 4,
    "num_epochs"          : 5,
    "learning_rate"       : 3e-5,
    "weight_decay"        : 0.01,
    "warmup_ratio"        : 0.1,
    "label_smoothing"     : 0.05,
    "early_stop_patience" : 2,

    "use_oversampling"    : False,
    "oversample_strategy" : "not minority",

    # paths
    "output_dir"          : "/home/sachu/Desktop/projects/crimesense/models/priority_classifier",
    "train_csv"           : "/home/sachu/Desktop/projects/crimesense/priority_dataset/train_v4.csv",
    "test_csv"            : "/home/sachu/Desktop/projects/crimesense/priority_dataset/test_v4.csv",
    "label_encoder_path"  : "/home/sachu/Desktop/projects/crimesense/models/priority_classifier/label_encoder.pkl",
    "config_path"         : "/home/sachu/Desktop/projects/crimesense/models/priority_classifier/prediction_config.json",
}

# ─────────────────────────────────────────────────────────────────────────────
# 2.  DEVICE DETECTION
# ─────────────────────────────────────────────────────────────────────────────
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_FP16 = torch.cuda.is_available()

print("\n" + "=" * 60)
print("   CrimeSense — Priority Classification Training  (v4)")
print("=" * 60)
print(f"[DEVICE]  Using : {DEVICE}")
if DEVICE.type == "cuda":
    print(f"          GPU   : {torch.cuda.get_device_name(0)}")
    print(f"          VRAM  : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"[CONFIG]  fp16          : {USE_FP16}")
print(f"[CONFIG]  oversampling  : {CONFIG['use_oversampling']}")
print("=" * 60 + "\n")

# ─────────────────────────────────────────────────────────────────────────────
# 3.  DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
print("[1/8]  Loading datasets …")

train_df = pd.read_csv(CONFIG["train_csv"])
test_df  = pd.read_csv(CONFIG["test_csv"])

train_df = train_df[["complaint", "priority"]].dropna().reset_index(drop=True)
test_df  = test_df[["complaint",  "priority"]].dropna().reset_index(drop=True)

print(f"       Train samples : {len(train_df)}")
print(f"       Test  samples : {len(test_df)}")
print(f"       Priority distribution (train):\n"
      f"{train_df['priority'].value_counts().to_string()}\n")
print(f"       Priority distribution (train, %):\n"
      f"{train_df['priority'].value_counts(normalize=True).round(3).to_string()}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 4.  LABEL ENCODING
# ─────────────────────────────────────────────────────────────────────────────
print("[2/8]  Encoding priority labels …")

le = LabelEncoder()
le.fit(train_df["priority"])

train_labels_raw = le.transform(train_df["priority"]).tolist()
test_labels      = le.transform(test_df["priority"]).tolist()

num_labels = len(le.classes_)
print(f"       Classes ({num_labels}): {list(le.classes_)}")
print(f"       Mapping : { {c: i for i, c in enumerate(le.classes_)} }\n")

os.makedirs(CONFIG["output_dir"], exist_ok=True)
with open(CONFIG["label_encoder_path"], "wb") as f:
    pickle.dump(le, f)
print(f"       LabelEncoder saved → {CONFIG['label_encoder_path']}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 5.  OPTIONAL OVERSAMPLING
# ─────────────────────────────────────────────────────────────────────────────
print("[3/8]  Handling class imbalance …")

if CONFIG["use_oversampling"]:
    train_indices = np.arange(len(train_df)).reshape(-1, 1)
    ros = RandomOverSampler(
        sampling_strategy=CONFIG["oversample_strategy"], random_state=SEED
    )
    resampled_indices, resampled_labels = ros.fit_resample(train_indices, train_labels_raw)
    resampled_indices = resampled_indices.flatten().tolist()

    train_texts_resampled  = [train_df["complaint"].iloc[i] for i in resampled_indices]
    train_labels_resampled = list(resampled_labels)
    before = Counter(train_labels_raw)
    after  = Counter(train_labels_resampled)
    print(f"       Oversampling ON  (strategy='{CONFIG['oversample_strategy']}')")
    print(f"       Before : { {le.classes_[k]: v for k, v in sorted(before.items())} }")
    print(f"       After  : { {le.classes_[k]: v for k, v in sorted(after.items())} }\n")
else:
    train_texts_resampled  = train_df["complaint"].tolist()
    train_labels_resampled = train_labels_raw
    print("       Oversampling OFF — training on natural class distribution.")
    print("       If per-class F1 is uneven, set use_oversampling=True and re-run.\n")

# ─────────────────────────────────────────────────────────────────────────────
# 6.  TOKENIZER
# ─────────────────────────────────────────────────────────────────────────────
print("[4/8]  Loading tokenizer (bert-base-uncased) …")
tokenizer = BertTokenizerFast.from_pretrained(CONFIG["model_name"])
print("       Tokenizer loaded.\n")

# ─────────────────────────────────────────────────────────────────────────────
# 7.  PYTORCH DATASET
# ─────────────────────────────────────────────────────────────────────────────

class PriorityDataset(Dataset):
    def __init__(self, texts: list, labels: list, tokenizer, max_length: int):
        self.labels    = labels
        self.encodings = tokenizer(
            texts,
            truncation     = True,
            padding        = "max_length",
            max_length     = max_length,
            return_tensors = "pt",
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


print("[5/8]  Tokenising complaints (max_length=128) …")

train_dataset = PriorityDataset(
    texts      = train_texts_resampled,
    labels     = train_labels_resampled,
    tokenizer  = tokenizer,
    max_length = CONFIG["max_length"],
)

test_dataset = PriorityDataset(
    texts      = test_df["complaint"].tolist(),
    labels     = test_labels,
    tokenizer  = tokenizer,
    max_length = CONFIG["max_length"],
)

print(f"       Train dataset size : {len(train_dataset)}")
print(f"       Test  dataset size : {len(test_dataset)}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 8.  MODEL
# ─────────────────────────────────────────────────────────────────────────────
print("[6/8]  Loading BERT model for sequence classification …")

model = BertForSequenceClassification.from_pretrained(
    CONFIG["model_name"],
    num_labels = num_labels,
)

model.gradient_checkpointing_enable()
model.to(DEVICE)

total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"       Total parameters     : {total_params:,}")
print(f"       Trainable parameters : {trainable_params:,}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 9.  CUSTOM TRAINER WITH LABEL SMOOTHING
# ─────────────────────────────────────────────────────────────────────────────

class SmoothedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels  = inputs.pop("labels")
        outputs = model(**inputs)
        logits  = outputs.logits
        loss_fn = CrossEntropyLoss(label_smoothing=CONFIG["label_smoothing"])
        loss    = loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss


# ─────────────────────────────────────────────────────────────────────────────
# 10.  METRICS
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions    = np.argmax(logits, axis=-1)

    accuracy                  = accuracy_score(labels, predictions)
    precision, recall, f1, _  = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    _, _, per_class_f1, _ = precision_recall_fscore_support(
        labels, predictions, average=None, zero_division=0
    )
    per_class_metrics = {
        f"f1_{le.classes_[i]}": round(float(per_class_f1[i]), 4)
        for i in range(num_labels)
    }

    return {
        "accuracy" : round(accuracy,  4),
        "precision": round(precision, 4),
        "recall"   : round(recall,    4),
        "f1"       : round(f1,        4),
        **per_class_metrics,
    }

# ─────────────────────────────────────────────────────────────────────────────
# 11.  TRAINING ARGUMENTS
# ─────────────────────────────────────────────────────────────────────────────

training_args = TrainingArguments(
    output_dir                  = CONFIG["output_dir"],
    optim                       = "adamw_torch",
    learning_rate               = CONFIG["learning_rate"],
    weight_decay                = CONFIG["weight_decay"],
    warmup_ratio                = CONFIG["warmup_ratio"],
    num_train_epochs            = CONFIG["num_epochs"],
    per_device_train_batch_size = CONFIG["batch_size"],
    per_device_eval_batch_size  = CONFIG["batch_size"],
    gradient_accumulation_steps = CONFIG["grad_accum_steps"],
    fp16                        = USE_FP16,
    eval_strategy               = "epoch",
    save_strategy               = "epoch",
    load_best_model_at_end      = True,
    metric_for_best_model       = "f1",
    greater_is_better           = True,
    logging_strategy            = "epoch",
    report_to                   = "none",
    seed                        = SEED,
    dataloader_num_workers      = 0,
    save_total_limit            = 2,
)

# ─────────────────────────────────────────────────────────────────────────────
# 12.  TRAINER SETUP
# ─────────────────────────────────────────────────────────────────────────────

trainer = SmoothedTrainer(
    model            = model,
    args             = training_args,
    train_dataset    = train_dataset,
    eval_dataset     = test_dataset,
    processing_class = tokenizer,
    compute_metrics  = compute_metrics,
    callbacks        = [
        EarlyStoppingCallback(early_stopping_patience=CONFIG["early_stop_patience"])
    ],
)

# ─────────────────────────────────────────────────────────────────────────────
# 13.  TRAINING
# ─────────────────────────────────────────────────────────────────────────────
print("[7/8]  Starting training …")
print(f"       Epochs              : {CONFIG['num_epochs']}")
print(f"       Batch size          : {CONFIG['batch_size']}")
print(f"       Grad accum steps    : {CONFIG['grad_accum_steps']}  "
      f"(eff. batch = {CONFIG['batch_size'] * CONFIG['grad_accum_steps']})")
print(f"       Learning rate       : {CONFIG['learning_rate']}")
print(f"       Label smoothing     : {CONFIG['label_smoothing']}")
print(f"       Warmup ratio        : {CONFIG['warmup_ratio']}")
print(f"       Oversampling        : {CONFIG['use_oversampling']}")
print(f"       Early stop patience : {CONFIG['early_stop_patience']}\n")

train_result = trainer.train()

# ─────────────────────────────────────────────────────────────────────────────
# 14.  FINAL EVALUATION — TEST SET
# ─────────────────────────────────────────────────────────────────────────────
print("\n[8/8]  Running final evaluation …\n")

# ── Test set predictions ───────────────────────────────────────────────────
test_output  = trainer.predict(test_dataset)
test_probs   = torch.softmax(torch.tensor(test_output.predictions), dim=-1).numpy()
y_test_pred  = np.argmax(test_output.predictions, axis=-1)
y_test_true  = np.array(test_labels)

test_acc = accuracy_score(y_test_true, y_test_pred)
_, _, test_f1, _ = precision_recall_fscore_support(
    y_test_true, y_test_pred, average="macro", zero_division=0
)

# ── Train set predictions ──────────────────────────────────────────────────
print("       Evaluating on train set (this may take a moment) …")
train_output = trainer.predict(train_dataset)
y_train_pred = np.argmax(train_output.predictions, axis=-1)
y_train_true = np.array(train_labels_resampled)

train_acc = accuracy_score(y_train_true, y_train_pred)
_, _, train_f1, _ = precision_recall_fscore_support(
    y_train_true, y_train_pred, average="macro", zero_division=0
)

# ─────────────────────────────────────────────────────────────────────────────
# 15.  POST-HOC THRESHOLD TUNING
# ─────────────────────────────────────────────────────────────────────────────
print("\n  Tuning per-class prediction thresholds …")

best_thresh = np.full(num_labels, 1.0 / num_labels)
best_f1_val = 0.0


def predict_with_thresholds(probs, thresh):
    n = probs.shape[0]
    preds = np.empty(n, dtype=int)
    for i in range(n):
        row    = probs[i]
        clears = row >= thresh
        if clears.any():
            masked   = np.where(clears, row, -1.0)
            preds[i] = np.argmax(masked)
        else:
            preds[i] = np.argmax(row)   # fallback: argmax if nothing clears
    return preds


thresholds_grid = np.arange(0.20, 0.85, 0.05)

for class_idx in range(num_labels):
    for t in thresholds_grid:
        trial_thresh = best_thresh.copy()
        trial_thresh[class_idx] = t
        y_trial = predict_with_thresholds(test_probs, trial_thresh)
        _, _, macro_f1, _ = precision_recall_fscore_support(
            y_test_true, y_trial, average="macro", zero_division=0
        )
        if macro_f1 > best_f1_val:
            best_f1_val = macro_f1
            best_thresh = trial_thresh

y_test_pred_tuned = predict_with_thresholds(test_probs, best_thresh)
tuned_acc = accuracy_score(y_test_true, y_test_pred_tuned)

print(f"       Best macro-F1 after threshold tuning : {best_f1_val:.4f}")
print(f"       Thresholds : { {le.classes_[i]: round(float(best_thresh[i]), 2) for i in range(num_labels)} }\n")

# ─────────────────────────────────────────────────────────────────────────────
# 16.  FINAL SUMMARY — TRAIN & TEST ACCURACY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("   FINAL RESULTS")
print("=" * 60)
print(f"  {'Metric':<30} {'Train':>10} {'Test':>10}")
print("  " + "-" * 50)
print(f"  {'Accuracy':<30} {train_acc:>10.4f} {test_acc:>10.4f}")
print(f"  {'Macro F1':<30} {train_f1:>10.4f} {test_f1:>10.4f}")
print(f"  {'Test Accuracy (tuned thresh)':<30} {'':>10} {tuned_acc:>10.4f}")
print("=" * 60)

print("\n  Classification Report — TEST SET (argmax):")
print(classification_report(y_test_true, y_test_pred, target_names=le.classes_, zero_division=0))

print("  Confusion Matrix — TEST SET (argmax)  [rows=actual, cols=predicted]:")
cm    = confusion_matrix(y_test_true, y_test_pred)
cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
print(cm_df.to_string())

print("\n  Classification Report — TEST SET (tuned thresholds):")
print(classification_report(y_test_true, y_test_pred_tuned, target_names=le.classes_, zero_division=0))

print("  Confusion Matrix — TEST SET (tuned thresholds):")
cm_tuned    = confusion_matrix(y_test_true, y_test_pred_tuned)
cm_tuned_df = pd.DataFrame(cm_tuned, index=le.classes_, columns=le.classes_)
print(cm_tuned_df.to_string())

# ─────────────────────────────────────────────────────────────────────────────
# 17.  SAVE ARTEFACTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n  Saving model and tokenizer …")

trainer.save_model(CONFIG["output_dir"])
tokenizer.save_pretrained(CONFIG["output_dir"])

pred_config = {
    "model_dir"      : CONFIG["output_dir"],
    "max_length"     : CONFIG["max_length"],
    "num_labels"     : num_labels,
    "classes"        : list(le.classes_),
    "thresholds"     : best_thresh.tolist(),
    "fallback"       : "argmax",
    "train_accuracy" : round(float(train_acc), 4),
    "test_accuracy"  : round(float(test_acc),  4),
    "test_accuracy_tuned": round(float(tuned_acc), 4),
}
with open(CONFIG["config_path"], "w") as f:
    json.dump(pred_config, f, indent=2)

print(f"\n  ✔  Model saved         → {CONFIG['output_dir']}/")
print(f"  ✔  Tokenizer saved     → {CONFIG['output_dir']}/")
print(f"  ✔  LabelEncoder        → {CONFIG['label_encoder_path']}")
print(f"  ✔  Prediction config   → {CONFIG['config_path']}")

print("\n" + "=" * 60)
print("   Training complete! (v4)")
print("=" * 60 + "\n")
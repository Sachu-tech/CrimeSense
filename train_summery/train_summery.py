"""
CrimeSense
==========
Fine-tunes facebook/bart-base for abstractive summarization of crime complaints.

Hardware target: NVIDIA RTX 2050 (4GB VRAM), 12GB RAM, Ubuntu Linux.

Usage:
    python crimesense_bart_train.py
    (Just set TRAIN_PATH and TEST_PATH below to your CSV file locations.)

Dataset format (CSV, both train and test files):
    complaint,summary
    "My motorcycle was stolen ...","Motorcycle stolen from shopping mall parking area."

WHY BART OVER FLAN-T5:
    BART (Bidirectional and Auto-Regressive Transformer) was specifically
    pretrained for text generation and summarization tasks using a denoising
    objective on large corpora including CNN/DailyMail news articles.
    This makes it significantly better than FLAN-T5 for summarization
    out of the box, requiring less fine-tuning data to produce quality summaries.

NOTE ON METRICS:
    ROUGE-1 / ROUGE-2 / ROUGE-L measure overlap between generated and
    reference summaries. A large gap between train and test scores usually
    means overfitting. HIGH ROUGE ALONE DOES NOT MEAN GOOD SUMMARIZATION --
    see the extractiveness diagnostic below. If your reference summaries are
    themselves verbatim spans of the source text, a model can score very
    well on ROUGE while doing nothing more than copying / deleting
    boilerplate sentences. Run diagnose_extractiveness() on your data before
    trusting the eval numbers.

Author: CrimeSense ML Team
"""

import os
import sys
import re
import logging
import random
import json

import numpy as np
import pandas as pd
import torch

from datasets import Dataset, DatasetDict
from transformers import (
    BartTokenizerFast,
    BartForConditionalGeneration,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
    set_seed,
)

try:
    import evaluate
except ImportError:
    print(
        "The 'evaluate' package is required but not installed.\n"
        "Install it with:  pip install evaluate rouge_score"
    )
    sys.exit(1)


# --------------------------------------------------------------------------- #
# Constants / Configuration
# --------------------------------------------------------------------------- #

# >>> EDIT THESE PATHS TO POINT AT YOUR OWN FILES <<<
TRAIN_PATH = "/home/sachu/Desktop/projects/crimesense/summery_dataset/train_expanded_clean.csv"
TEST_PATH  = "/home/sachu/Desktop/projects/crimesense/summery_dataset/test_expanded_clean.csv"
OUTPUT_DIR = "/home/sachu/Desktop/projects/crimesense/models/bart_summarizer"
# >>> ------------------------------------------- <<<

# BART-base: 139M params, fits comfortably in 4GB VRAM with fp16 + gradient checkpointing.
# Switch to "facebook/bart-large-cnn" if you have 8GB+ VRAM and want even better quality.
MODEL_NAME = "facebook/bart-base"
SEED = 42

# BART uses a BPE tokenizer; 1024 is its max but 512 is plenty for complaints.
MAX_INPUT_LENGTH  = 512
MAX_TARGET_LENGTH = 64

# Tuned for 4GB VRAM: small batch + high gradient accumulation = effective batch of 16.
LEARNING_RATE               = 2e-5   # Lower than T5; BART prefers smaller LR
BATCH_SIZE                  = 2
GRADIENT_ACCUMULATION_STEPS = 8      # Effective batch size = 2 * 8 = 16
WEIGHT_DECAY                = 0.01
WARMUP_RATIO                = 0.1
NUM_TRAIN_EPOCHS            = 5
EARLY_STOPPING_PATIENCE     = 2

# How much of a summary's WORDS are allowed to also appear verbatim as a
# contiguous substring of the source complaint before we consider the
# example "extractive" rather than "abstractive". See diagnose_extractiveness().
EXTRACTIVE_SUBSTRING_WARN_THRESHOLD = 0.20  # warn if >20% of rows are pure copies

# BART does NOT use instruction prompts -- input is plain text.
# The model already knows how to summarize from pretraining.
# No PROMPT_TEMPLATE needed.

MODEL_SAVE_DIR = os.path.join(OUTPUT_DIR, "final_model")
LOGS_DIR       = os.path.join(OUTPUT_DIR, "logs")
METRICS_PATH   = os.path.join(OUTPUT_DIR, "final_metrics.json")


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("CrimeSense-BART")


# --------------------------------------------------------------------------- #
# Helper functions
# --------------------------------------------------------------------------- #

def set_global_seed(seed: int = SEED) -> None:
    """Ensure reproducibility across runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)
    logger.info(f"Global seed set to {seed}")


def create_output_dirs(output_dir: str) -> None:
    """Create all necessary output directories."""
    for path in [
        output_dir,
        os.path.join(output_dir, "final_model"),
        os.path.join(output_dir, "logs"),
        os.path.join(output_dir, "checkpoints"),
    ]:
        os.makedirs(path, exist_ok=True)
    logger.info(f"Output directories ready under: {output_dir}")


def detect_device() -> torch.device:
    """Automatically detect CUDA availability."""
    if torch.cuda.is_available():
        device   = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        logger.info(f"CUDA detected: {gpu_name} ({vram_gb:.2f} GB VRAM). Using GPU.")
    else:
        device = torch.device("cpu")
        logger.warning("CUDA not available. Falling back to CPU (training will be slow).")
    return device


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", str(text).lower())


def diagnose_extractiveness(df: pd.DataFrame, label: str = "dataset") -> float:
    """
    Check whether reference summaries are just verbatim spans copied out of
    the source complaint. If most of them are, a fine-tuned model will learn
    to copy/strip-boilerplate rather than genuinely summarize, no matter how
    well it is trained -- this is a DATA problem, not something hyperparameters
    can fix.

    Returns the fraction of rows where the summary is an exact substring of
    the complaint, and logs a loud warning if that fraction is high.
    """
    is_substring = df.apply(
        lambda r: _normalize(r["summary"]) in _normalize(r["complaint"]),
        axis=1,
    )
    copy_rate = float(is_substring.mean())

    logger.info(
        f"[{label}] Extractiveness check: {copy_rate * 100:.1f}% of summaries "
        f"are exact verbatim substrings of their complaint."
    )

    if copy_rate >= EXTRACTIVE_SUBSTRING_WARN_THRESHOLD:
        logger.warning(
            "=" * 78 + "\n"
            f"WARNING: {copy_rate * 100:.1f}% of '{label}' summaries are pure "
            "copy-paste spans of the complaint text.\n"
            "Training on this data will teach the model to COPY, not to "
            "SUMMARIZE -- it will learn to strip boilerplate sentences and "
            "regurgitate the rest verbatim. High ROUGE scores from this data "
            "do NOT indicate real abstractive quality.\n"
            "Fix options:\n"
            "  1) Rewrite reference summaries so they paraphrase/compress the\n"
            "     source rather than quoting it (ideally by a human or a\n"
            "     separate paraphrasing pass), OR\n"
            "  2) If boilerplate-stripping is genuinely all you need, treat\n"
            "     this as an extractive/rule-based task instead of fine-tuning\n"
            "     a generative model for it.\n"
            + "=" * 78
        )

    return copy_rate


def load_and_validate_dataset(data_path: str, label: str = "dataset") -> pd.DataFrame:
    """Load a CSV dataset and validate its structure."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"{label.capitalize()} file not found at: {data_path}")

    try:
        df = pd.read_csv(data_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to read CSV file at {data_path}: {exc}") from exc

    required_columns = {"complaint", "summary"}
    if not required_columns.issubset(set(df.columns)):
        raise ValueError(
            f"{label.capitalize()} dataset must contain columns {required_columns}. "
            f"Found columns: {list(df.columns)}"
        )

    initial_len = len(df)
    df = df.dropna(subset=["complaint", "summary"]).reset_index(drop=True)
    df["complaint"] = df["complaint"].astype(str).str.strip()
    df["summary"]   = df["summary"].astype(str).str.strip()
    df = df[(df["complaint"].str.len() > 0) & (df["summary"].str.len() > 0)].reset_index(drop=True)

    dropped = initial_len - len(df)
    if dropped > 0:
        logger.warning(f"Dropped {dropped} rows with missing/empty values from {label} set.")

    if len(df) < 10:
        raise ValueError(
            f"{label.capitalize()} dataset too small after cleaning ({len(df)} rows). "
            f"Provide at least 10 valid examples."
        )

    logger.info(f"Loaded {label} dataset: {len(df)} valid rows.")

    # Data quality check -- see function docstring. This does not block
    # training (you may be intentionally doing boilerplate stripping), but
    # it will tell you loudly if that's what's happening.
    diagnose_extractiveness(df, label=label)

    return df


def build_dataset_dict(train_df: pd.DataFrame, test_df: pd.DataFrame) -> DatasetDict:
    """Wrap train and test dataframes into a HuggingFace DatasetDict."""
    dataset_dict = DatasetDict({
        "train":      Dataset.from_pandas(train_df, preserve_index=False),
        "validation": Dataset.from_pandas(test_df,  preserve_index=False),
    })
    logger.info(
        f"Dataset ready -> train: {len(dataset_dict['train'])} | "
        f"validation: {len(dataset_dict['validation'])}"
    )
    return dataset_dict


def preprocess_function(examples, tokenizer):
    """
    Tokenize inputs and targets for BART.

    BART difference from T5:
    - Input is plain text (no instruction prompt needed).
    - Use tokenizer(...) for inputs and text_target=... for labels.
    - BART's tokenizer handles the BOS/EOS tokens automatically.
    """
    # Plain complaint text -- no prompt wrapping needed for BART.
    inputs = [complaint for complaint in examples["complaint"]]

    model_inputs = tokenizer(
        inputs,
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        padding=False,   # DataCollator handles padding dynamically.
    )

    labels = tokenizer(
        text_target=examples["summary"],
        max_length=MAX_TARGET_LENGTH,
        truncation=True,
        padding=False,
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def build_compute_metrics_fn(tokenizer):
    """Return a compute_metrics function for ROUGE-1/2/L evaluation."""
    rouge_metric = evaluate.load("rouge")

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]

        # Replace -100 (ignored index) before decoding.
        preds  = np.where(preds  != -100, preds,  tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        decoded_preds  = tokenizer.batch_decode(preds,  skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        decoded_preds  = [pred.strip()  for pred  in decoded_preds]
        decoded_labels = [label.strip() for label in decoded_labels]

        result = rouge_metric.compute(
            predictions=decoded_preds,
            references=decoded_labels,
            use_stemmer=True,
        )

        result = {
            "rouge1": round(result["rouge1"] * 100, 4),
            "rouge2": round(result["rouge2"] * 100, 4),
            "rougeL": round(result["rougeL"] * 100, 4),
        }

        gen_lens = [len(tokenizer.encode(pred)) for pred in decoded_preds]
        result["gen_len"] = round(float(np.mean(gen_lens)), 4)

        return result

    return compute_metrics


def build_training_arguments(output_dir: str, device: torch.device) -> Seq2SeqTrainingArguments:
    """Construct Seq2SeqTrainingArguments tuned for RTX 2050 (4GB VRAM)."""
    use_fp16 = device.type == "cuda"

    args = Seq2SeqTrainingArguments(
        output_dir=os.path.join(output_dir, "checkpoints"),

        # Evaluation and saving.
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        greater_is_better=True,
        save_total_limit=2,

        # Logging.
        logging_strategy="steps",
        logging_steps=10,
        logging_dir=LOGS_DIR,
        report_to=["none"],

        # Optimizer.
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        num_train_epochs=NUM_TRAIN_EPOCHS,

        # Batch / memory settings for 4GB VRAM.
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        fp16=use_fp16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},

        # Generation settings for evaluation.
        predict_with_generate=True,
        generation_max_length=MAX_TARGET_LENGTH,
        # num_beams=4 during eval gives better ROUGE scores.
        generation_num_beams=4,

        # Misc.
        seed=SEED,
        dataloader_num_workers=2,
    )
    return args


def save_artifacts(
    trainer: Seq2SeqTrainer,
    tokenizer,
    output_dir: str,
    eval_metrics: dict,
) -> None:
    """Persist model, tokenizer, training arguments, metrics and trainer state."""
    final_model_dir = os.path.join(output_dir, "final_model")
    os.makedirs(final_model_dir, exist_ok=True)

    # Re-enable KV caching before saving -- it was turned off only to make
    # gradient checkpointing work during training. Anyone loading this model
    # later for inference should get fast generation by default.
    trainer.model.config.use_cache = True
    if hasattr(trainer.model, "generation_config"):
        trainer.model.generation_config.use_cache = True

    logger.info(f"Saving final model and tokenizer to: {final_model_dir}")
    trainer.save_model(final_model_dir)
    tokenizer.save_pretrained(final_model_dir)

    training_args_path = os.path.join(output_dir, "training_args.json")
    with open(training_args_path, "w", encoding="utf-8") as f:
        json.dump(trainer.args.to_dict(), f, indent=2, default=str)
    logger.info(f"Training arguments saved to: {training_args_path}")

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_metrics, f, indent=2)
    logger.info(f"Final metrics saved to: {METRICS_PATH}")

    trainer_state_path = os.path.join(output_dir, "trainer_state.json")
    trainer.state.save_to_json(trainer_state_path)
    logger.info(f"Trainer state saved to: {trainer_state_path}")


# --------------------------------------------------------------------------- #
# Main training pipeline
# --------------------------------------------------------------------------- #

def main() -> None:
    try:
        logger.info("=== CrimeSense: BART Fine-Tuning Pipeline ===")
        logger.info(f"Model     : {MODEL_NAME}")
        logger.info(f"Train path: {TRAIN_PATH}")
        logger.info(f"Test path : {TEST_PATH}")
        logger.info(f"Output dir: {OUTPUT_DIR}")

        # 1. Reproducibility.
        set_global_seed(SEED)

        # 2. Output directories.
        create_output_dirs(OUTPUT_DIR)

        # 3. Device detection.
        device = detect_device()

        # 4. Load and validate data (includes extractiveness diagnostic).
        train_df     = load_and_validate_dataset(TRAIN_PATH, label="train")
        test_df      = load_and_validate_dataset(TEST_PATH,  label="test")
        dataset_dict = build_dataset_dict(train_df, test_df)

        # 5. Load BART tokenizer and model.
        logger.info(f"Loading tokenizer and model: {MODEL_NAME}")
        tokenizer = BartTokenizerFast.from_pretrained(MODEL_NAME)
        model     = BartForConditionalGeneration.from_pretrained(MODEL_NAME)
        model.to(device)

        # Disable KV cache for TRAINING only -- incompatible with gradient
        # checkpointing. Generation uses model.generation_config.use_cache,
        # which we keep True so that in-training eval (predict_with_generate)
        # still benefits from KV caching and isn't needlessly slow.
        model.config.use_cache = False
        if hasattr(model, "generation_config"):
            model.generation_config.use_cache = True

        # 6. Tokenize dataset.
        logger.info("Tokenizing dataset...")
        tokenized_datasets = dataset_dict.map(
            lambda examples: preprocess_function(examples, tokenizer),
            batched=True,
            remove_columns=dataset_dict["train"].column_names,
            desc="Tokenizing",
        )

        # 7. Data collator -- handles dynamic padding per batch (saves VRAM).
        data_collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            label_pad_token_id=-100,
            padding=True,
        )

        # 8. Metrics.
        compute_metrics = build_compute_metrics_fn(tokenizer)

        # 9. Training arguments.
        training_args = build_training_arguments(OUTPUT_DIR, device)

        # 10. Early stopping.
        early_stopping_callback = EarlyStoppingCallback(
            early_stopping_patience=EARLY_STOPPING_PATIENCE
        )

        # 11. Trainer.
        trainer = Seq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_datasets["train"],
            eval_dataset=tokenized_datasets["validation"],
            processing_class=tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[early_stopping_callback],
        )

        # 12. Train.
        logger.info("Starting training...")
        train_result = trainer.train()
        logger.info("Training complete.")

        # 13. Final evaluation on TEST and TRAIN sets.
        logger.info("Running final evaluation on TEST set...")
        test_metrics_raw = trainer.evaluate(
            eval_dataset=tokenized_datasets["validation"],
            metric_key_prefix="test",
        )

        logger.info("Running final evaluation on TRAIN set...")
        train_metrics_raw = trainer.evaluate(
            eval_dataset=tokenized_datasets["train"],
            metric_key_prefix="train_eval",
        )

        combined_metrics = {
            "train_runtime_seconds": train_result.metrics.get("train_runtime"),
            "train_loss": train_result.metrics.get("train_loss"),
            **train_metrics_raw,
            **test_metrics_raw,
        }

        logger.info("=== Final Metrics ===")
        logger.info("--- TRAIN set (ROUGE) ---")
        for key, value in train_metrics_raw.items():
            logger.info(f"  {key}: {value}")
        logger.info("--- TEST set (ROUGE) ---")
        for key, value in test_metrics_raw.items():
            logger.info(f"  {key}: {value}")
        logger.info(f"  train_loss: {combined_metrics['train_loss']}")

        # 14. Save everything.
        save_artifacts(trainer, tokenizer, OUTPUT_DIR, combined_metrics)

        logger.info("=== CrimeSense BART pipeline finished successfully ===")

    except FileNotFoundError as e:
        logger.error(f"File error: {e}")
        sys.exit(1)
    except ValueError as e:
        logger.error(f"Data validation error: {e}")
        sys.exit(1)
    except RuntimeError as e:
        logger.error(f"Runtime error (possibly OOM or CUDA issue): {e}")
        sys.exit(1)
    except Exception as e:  # noqa: BLE001
        logger.exception(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
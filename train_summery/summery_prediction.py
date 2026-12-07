"""
CrimeSense Inference Script
============================
Loads a fine-tuned BART checkpoint and generates a one-sentence summary
for crime complaints, entered one after another until you choose to exit.
"""

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# === Set your model path here ===
MODEL_DIR = "/home/sachu/Desktop/projects/crimesense/models/bart_summarizer/final_model"

PROMPT_TEMPLATE = (
    "Generate a one-sentence factual summary of the following crime complaint.\n"
    "Complaint:\n{complaint}\n"
    "Summary:"
)

EXIT_COMMANDS = {"exit", "quit", "q"}


def load_model(model_dir: str):
    """Load the fine-tuned tokenizer and model, placing the model on GPU if available."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
    model.to(device)
    model.eval()
    return model, tokenizer, device


def summarize_complaint(
    complaint: str,
    model,
    tokenizer,
    device,
    max_input_length: int = 512,
    max_target_length: int = 64,
) -> str:
    """Generate a one-sentence factual summary for a single complaint."""
    prompt = PROMPT_TEMPLATE.format(complaint=complaint.strip())

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=max_input_length,
        truncation=True,
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_length=max_target_length,
            num_beams=4,
            early_stopping=True,
        )

    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return summary.strip()


def main():
    try:
        model, tokenizer, device = load_model(MODEL_DIR)
    except Exception as exc:
        print(f"Failed to load model from {MODEL_DIR}: {exc}")
        return

    print("CrimeSense ready. Type a complaint and press Enter to summarize.")
    print("Type 'exit', 'quit', or 'q' to stop.\n")

    while True:
        complaint = input("Enter the crime complaint: ").strip()

        if not complaint:
            print("No complaint text entered. Try again, or type 'exit' to quit.\n")
            continue

        if complaint.lower() in EXIT_COMMANDS:
            print("Exiting CrimeSense. Goodbye.")
            break

        summary = summarize_complaint(complaint, model, tokenizer, device)
        print("\n=== CrimeSense Summary ===")
        print(summary)
        print()


if __name__ == "__main__":
    main()
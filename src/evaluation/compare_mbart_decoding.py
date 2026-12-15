
import json
import random
from pathlib import Path

import torch
from transformers import MBart50Tokenizer, MBartForConditionalGeneration
from peft import PeftModel


# =========================
# Configuration
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_NAME = "facebook/mbart-large-50"

ADAPTER_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "mbart50_ar_full_training"
    / "best_adapter"
)

VALIDATION_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "AEConvs_standardized"
    / "validation.jsonl"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "checkpoints"
    / "mbart50_ar_full_training"
    / "decoding_comparison.json"
)

NUM_SAMPLES = 10
MAX_SOURCE_LENGTH = 384
MAX_NEW_TOKENS = 100

LANGUAGE = "ar_AR"


# =========================
# Reproducibility
# =========================

random.seed(42)
torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# =========================
# Load validation data
# =========================

def load_validation_data():

    samples = []

    with open(VALIDATION_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                samples.append(json.loads(line))

    random.Random(42).shuffle(samples)

    return samples[:NUM_SAMPLES]


# =========================
# Format dialogue context
# =========================

def format_context(sample):

    context = sample["context"]
    formatted_turns = []

    for turn in context:
        role = turn.get("role", "unknown")
        text = turn.get("text", "").strip()

        if text:
            formatted_turns.append(f"{role}: {text}")

    return "\n".join(formatted_turns)


# =========================
# Load model
# =========================

def load_model():

    print("Loading tokenizer...")

    tokenizer = MBart50Tokenizer.from_pretrained(
        MODEL_NAME,
        src_lang=LANGUAGE,
        tgt_lang=LANGUAGE
    )

    print("Loading base model...")

    base_model = MBartForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16
    )

    print("Loading trained LoRA adapter...")

    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_PATH)
    )

    model.eval()

    if torch.cuda.is_available():
        model = model.to("cuda")
        print("Using GPU:", torch.cuda.get_device_name(0))
    else:
        model = model.to("cpu")
        print("Using CPU")

    return tokenizer, model


# =========================
# Generate response
# =========================

def generate_response(
    tokenizer,
    model,
    context,
    method
):

    inputs = tokenizer(
        context,
        max_length=MAX_SOURCE_LENGTH,
        truncation=True,
        return_tensors="pt"
    )

    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}

    generation_args = {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"],
        "max_new_tokens": MAX_NEW_TOKENS,
        "forced_bos_token_id": tokenizer.lang_code_to_id[LANGUAGE],
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }

    if method == "greedy":

        generation_args.update({
            "num_beams": 1,
            "do_sample": False,
        })

    elif method == "beam":

        generation_args.update({
            "num_beams": 4,
            "do_sample": False,
            "no_repeat_ngram_size": 3,
            "early_stopping": True,
        })

    elif method == "sampling":

        generation_args.update({
            "do_sample": True,
            "temperature": 0.8,
            "top_p": 0.9,
            "top_k": 50,
            "repetition_penalty": 1.1,
        })

    with torch.no_grad():

        output_ids = model.generate(**generation_args)

    response = tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True
    )

    return response.strip()


# =========================
# Main evaluation
# =========================

def main():

    print("=" * 60)
    print("mBART Decoding Comparison")
    print("=" * 60)

    samples = load_validation_data()

    print(f"Loaded {len(samples)} validation samples.")

    tokenizer, model = load_model()

    results = []

    methods = ["greedy", "beam", "sampling"]

    for index, sample in enumerate(samples, start=1):

        context = format_context(sample)
        reference = sample["response"]["text"]

        print(f"\nSample {index}/{len(samples)}")

        sample_result = {
            "sample_id": index,
            "context": context,
            "reference": reference,
            "generations": {}
        }

        for method in methods:

            # Keep sampling reproducible for each sample.
            if method == "sampling":
                torch.manual_seed(42 + index)

                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(42 + index)

            prediction = generate_response(
                tokenizer,
                model,
                context,
                method
            )

            sample_result["generations"][method] = prediction

            print(f"\n[{method.upper()}]")
            print(prediction)

        results.append(sample_result)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n" + "=" * 60)
    print("Comparison completed successfully.")
    print("Results saved to:")
    print(OUTPUT_FILE)
    print("=" * 60)


if __name__ == "__main__":
    main()

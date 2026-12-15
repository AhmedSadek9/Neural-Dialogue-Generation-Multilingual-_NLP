
import json
import random
import re
from pathlib import Path
from collections import Counter

import torch
from transformers import (
    MBart50Tokenizer,
    MBartForConditionalGeneration
)
from peft import PeftModel


# =========================================================
# Configuration
# =========================================================

MODEL_NAME = "facebook/mbart-large-50"

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ADAPTER_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "mbart50_ar_full_training"
    / "best_adapter"
)

VALIDATION_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "AEConvs_standardized"
    / "validation.jsonl"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "mbart50_ar_full_training"
    / "quality_evaluation_50.json"
)

LANGUAGE = "ar_AR"

NUM_SAMPLES = 50
MAX_SOURCE_LENGTH = 384
MAX_NEW_TOKENS = 80

SEED = 42


# =========================================================
# Text Processing
# =========================================================

def normalize_text(text):

    text = text.strip().lower()

    # Remove Arabic diacritics and tatweel.
    text = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text)

    # Normalize punctuation spacing.
    text = re.sub(r"\s+([،؛؟.!,:])", r"\1", text)

    return text.strip()


def tokenize_words(text):

    return normalize_text(text).split()


# =========================================================
# ROUGE-L
# =========================================================

def lcs_length(reference, prediction):

    # Memory-efficient longest common subsequence.
    previous = [0] * (len(prediction) + 1)

    for ref_word in reference:

        current = [0] * (len(prediction) + 1)

        for j, pred_word in enumerate(prediction, start=1):

            if ref_word == pred_word:
                current[j] = previous[j - 1] + 1
            else:
                current[j] = max(
                    previous[j],
                    current[j - 1]
                )

        previous = current

    return previous[-1]


def rouge_l(reference, prediction):

    ref_words = tokenize_words(reference)
    pred_words = tokenize_words(prediction)

    if not ref_words or not pred_words:
        return 0.0

    common = lcs_length(ref_words, pred_words)

    precision = common / len(pred_words)
    recall = common / len(ref_words)

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
        / (precision + recall)
    )


# =========================================================
# Diversity Metrics
# =========================================================

def get_ngrams(words, n):

    if len(words) < n:
        return []

    return [
        tuple(words[i:i + n])
        for i in range(len(words) - n + 1)
    ]


def distinct_metrics(predictions):

    all_unigrams = []
    all_bigrams = []

    for prediction in predictions:

        words = tokenize_words(prediction)

        all_unigrams.extend(
            get_ngrams(words, 1)
        )

        all_bigrams.extend(
            get_ngrams(words, 2)
        )

    distinct_1 = (
        len(set(all_unigrams)) / len(all_unigrams)
        if all_unigrams else 0.0
    )

    distinct_2 = (
        len(set(all_bigrams)) / len(all_bigrams)
        if all_bigrams else 0.0
    )

    return {
        "distinct_1": distinct_1,
        "distinct_2": distinct_2,
        "total_unigrams": len(all_unigrams),
        "unique_unigrams": len(set(all_unigrams)),
        "total_bigrams": len(all_bigrams),
        "unique_bigrams": len(set(all_bigrams))
    }


def repetition_rate(predictions):

    total_ngrams = 0
    repeated_ngrams = 0

    for prediction in predictions:

        words = tokenize_words(prediction)

        for n in (1, 2, 3):

            ngrams = get_ngrams(words, n)

            total_ngrams += len(ngrams)

            if ngrams:
                counts = Counter(ngrams)

                repeated_ngrams += sum(
                    count - 1
                    for count in counts.values()
                    if count > 1
                )

    if total_ngrams == 0:
        return 0.0

    return repeated_ngrams / total_ngrams


# =========================================================
# Load Samples
# =========================================================

def load_samples(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Validation file not found: {path}"
        )

    samples = []

    with path.open("r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            item = json.loads(line)

            context = item["context"]
            response = item["response"]

            if isinstance(response, dict):
                response = response["text"]

            context_text = "\n".join(
                f'{turn["role"]}: {turn["text"]}'
                for turn in context
            )

            if context_text.strip() and response.strip():

                samples.append({
                    "context": context_text,
                    "reference": response
                })

    if len(samples) < NUM_SAMPLES:
        raise ValueError(
            f"Expected {NUM_SAMPLES} samples, "
            f"found {len(samples)}"
        )

    rng = random.Random(SEED)

    return rng.sample(samples, NUM_SAMPLES)


# =========================================================
# Generate
# =========================================================

def generate_response(
    tokenizer,
    model,
    context,
    language_id
):

    inputs = tokenizer(
        context,
        max_length=MAX_SOURCE_LENGTH,
        truncation=True,
        return_tensors="pt"
    )

    inputs = {
        key: value.to("cuda")
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        generated_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=1,
            do_sample=False,
            forced_bos_token_id=language_id
        )

    return tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True
    ).strip()


# =========================================================
# Main Evaluation
# =========================================================

def main():

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    print("=" * 65)
    print("mBART Arabic Generation Quality Evaluation")
    print("=" * 65)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if not ADAPTER_PATH.exists():
        raise FileNotFoundError(
            f"Adapter not found: {ADAPTER_PATH}"
        )

    print("GPU:", torch.cuda.get_device_name(0))

    # -----------------------------------------------------
    # Load data
    # -----------------------------------------------------

    print("\nLoading validation samples...")

    samples = load_samples(VALIDATION_PATH)

    print("Samples selected:", len(samples))

    # -----------------------------------------------------
    # Load tokenizer
    # -----------------------------------------------------

    print("\nLoading tokenizer...")

    tokenizer = MBart50Tokenizer.from_pretrained(
        MODEL_NAME
    )

    tokenizer.src_lang = LANGUAGE
    tokenizer.tgt_lang = LANGUAGE

    language_id = tokenizer.lang_code_to_id[LANGUAGE]

    # -----------------------------------------------------
    # Load model
    # -----------------------------------------------------

    print("\nLoading base model...")

    base_model = MBartForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True
    )

    print("\nLoading trained LoRA adapter...")

    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_PATH)
    )

    model.to("cuda")
    model.eval()

    # -----------------------------------------------------
    # Generate responses
    # -----------------------------------------------------

    results = []

    predictions = []
    references = []

    print("\nGenerating responses...\n")

    for index, sample in enumerate(samples, start=1):

        prediction = generate_response(
            tokenizer,
            model,
            sample["context"],
            language_id
        )

        reference = sample["reference"]

        predictions.append(prediction)
        references.append(reference)

        result = {
            "sample_id": index,
            "context": sample["context"],
            "reference": reference,
            "generated": prediction,
            "exact_match": (
                normalize_text(reference)
                == normalize_text(prediction)
            ),
            "rouge_l": rouge_l(
                reference,
                prediction
            ),
            "reference_words": len(
                tokenize_words(reference)
            ),
            "generated_words": len(
                tokenize_words(prediction)
            )
        }

        results.append(result)

        print("=" * 65)
        print(f"SAMPLE {index}/{NUM_SAMPLES}")
        print("-" * 65)
        print("REFERENCE:", reference)
        print("GENERATED:", prediction)
        print(f"ROUGE-L: {result['rouge_l']:.4f}")
        print()

    # -----------------------------------------------------
    # Aggregate Metrics
    # -----------------------------------------------------

    exact_matches = sum(
        result["exact_match"]
        for result in results
    )

    average_rouge = sum(
        result["rouge_l"]
        for result in results
    ) / len(results)

    average_reference_length = sum(
        result["reference_words"]
        for result in results
    ) / len(results)

    average_generated_length = sum(
        result["generated_words"]
        for result in results
    ) / len(results)

    diversity = distinct_metrics(predictions)

    repetition = repetition_rate(predictions)

    empty_responses = sum(
        not prediction.strip()
        for prediction in predictions
    )

    metrics = {
        "num_samples": len(results),
        "exact_match_count": exact_matches,
        "exact_match_rate": exact_matches / len(results),
        "average_rouge_l": average_rouge,
        "average_reference_length_words": average_reference_length,
        "average_generated_length_words": average_generated_length,
        "distinct_1": diversity["distinct_1"],
        "distinct_2": diversity["distinct_2"],
        "repetition_rate": repetition,
        "empty_response_count": empty_responses,
        "diversity_details": diversity
    }

    # -----------------------------------------------------
    # Display summary
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("FINAL QUALITY METRICS")
    print("=" * 65)

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    # -----------------------------------------------------
    # Save results
    # -----------------------------------------------------

    output = {
        "model": MODEL_NAME,
        "adapter": str(ADAPTER_PATH),
        "language": LANGUAGE,
        "decoding": {
            "method": "greedy",
            "num_beams": 1,
            "do_sample": False,
            "max_new_tokens": MAX_NEW_TOKENS
        },
        "seed": SEED,
        "metrics": metrics,
        "samples": results
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\nResults saved to:")
    print(OUTPUT_PATH)

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()

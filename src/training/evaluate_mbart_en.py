
import json
import math
import random
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import MBart50Tokenizer, MBartForConditionalGeneration


# ============================================================
# CONFIGURATION
# ============================================================

BASE_MODEL = "facebook/mbart-large-50"

ADAPTER_PATH = Path(
    "checkpoints/mbart50_en_full_training/best_adapter"
)

TEST_FILE = Path(
    "data/processed/DailyDialog_standardized/test.jsonl"
)

OUTPUT_DIR = Path("evaluation/mbart50_english")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "english_test_results.jsonl"
SUMMARY_FILE = OUTPUT_DIR / "english_test_summary.json"

NUM_SAMPLES = 200
RANDOM_SEED = 42

MAX_SOURCE_LENGTH = 384
MAX_TARGET_LENGTH = 128
MAX_NEW_TOKENS = 100

NUM_BEAMS = 4
BATCH_SIZE = 1


# ============================================================
# METRICS
# ============================================================

def tokenize_words(text):
    return re.findall(r"\b\w+\b", text.lower())


def lcs_length(a, b):
    """Calculate Longest Common Subsequence length."""
    previous = [0] * (len(b) + 1)

    for word_a in a:
        current = [0]

        for j, word_b in enumerate(b, start=1):
            if word_a == word_b:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[j - 1]))

        previous = current

    return previous[-1]


def rouge_l(reference, generated):
    ref_tokens = tokenize_words(reference)
    gen_tokens = tokenize_words(generated)

    if not ref_tokens or not gen_tokens:
        return 0.0

    lcs = lcs_length(ref_tokens, gen_tokens)

    precision = lcs / len(gen_tokens)
    recall = lcs / len(ref_tokens)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def calculate_diversity(responses):
    all_unigrams = []
    all_bigrams = []

    for response in responses:
        tokens = tokenize_words(response)

        all_unigrams.extend(tokens)
        all_bigrams.extend(
            tuple(tokens[i:i + 2])
            for i in range(len(tokens) - 1)
        )

    distinct_1 = (
        len(set(all_unigrams)) / len(all_unigrams)
        if all_unigrams else 0.0
    )

    distinct_2 = (
        len(set(all_bigrams)) / len(all_bigrams)
        if all_bigrams else 0.0
    )

    return distinct_1, distinct_2


def calculate_repetition_rate(responses):
    total_tokens = 0
    repeated_tokens = 0

    for response in responses:
        tokens = tokenize_words(response)
        seen = set()

        for token in tokens:
            total_tokens += 1

            if token in seen:
                repeated_tokens += 1
            else:
                seen.add(token)

    if total_tokens == 0:
        return 0.0

    return repeated_tokens / total_tokens


# ============================================================
# DATA LOADING
# ============================================================

def load_test_data():
    samples = []

    with open(TEST_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            item = json.loads(line)

            context = item["context"]
            response = item["response"]

            if isinstance(response, dict):
                reference = response["text"]
            else:
                reference = response

            context_lines = []

            for turn in context:
                role = turn.get("role", "unknown")
                text = turn.get("text", "").strip()

                if text:
                    context_lines.append(f"{role}: {text}")

            if not context_lines or not reference.strip():
                continue

            source = "\n".join(context_lines)

            samples.append({
                "conversation_id": item.get("conversation_id"),
                "source": source,
                "reference": reference.strip()
            })

    if len(samples) < NUM_SAMPLES:
        raise ValueError(
            f"Only {len(samples)} valid samples found. "
            f"Expected at least {NUM_SAMPLES}."
        )

    random.seed(RANDOM_SEED)
    selected = random.sample(samples, NUM_SAMPLES)

    return selected


# ============================================================
# MODEL LOADING
# ============================================================

def load_model():
    print("\nLoading English tokenizer...")

    tokenizer = MBart50Tokenizer.from_pretrained(
        str(ADAPTER_PATH),
        src_lang="en_XX",
        tgt_lang="en_XX"
    )

    tokenizer.src_lang = "en_XX"
    tokenizer.tgt_lang = "en_XX"

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    dtype = torch.float16 if device.type == "cuda" else torch.float32

    print("\nLoading base mBART...")

    base_model = MBartForConditionalGeneration.from_pretrained(
        BASE_MODEL,
        torch_dtype=dtype
    )

    print("\nLoading English LoRA adapter...")

    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_PATH)
    )

    model.to(device)
    model.eval()

    print("\nModel loaded successfully!")
    print(f"Device: {device}")

    return tokenizer, model, device


# ============================================================
# EVALUATION
# ============================================================

def evaluate():
    print("=" * 65)
    print("ENGLISH mBART TEST SET EVALUATION")
    print("=" * 65)

    samples = load_test_data()

    print(f"\nSelected samples: {len(samples)}")
    print(f"Random seed: {RANDOM_SEED}")

    tokenizer, model, device = load_model()

    forced_bos_id = tokenizer.lang_code_to_id["en_XX"]

    results = []

    total_loss = 0.0
    total_target_tokens = 0

    generated_responses = []
    rouge_scores = []

    print("\nStarting evaluation...\n")

    for index, sample in enumerate(samples, start=1):

        source = sample["source"]
        reference = sample["reference"]

        # Tokenize input
        inputs = tokenizer(
            source,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_SOURCE_LENGTH
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        # Tokenize reference for teacher-forced loss
        target = tokenizer(
            text_target=reference,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_TARGET_LENGTH
        )

        labels = target["input_ids"].to(device)

        labels_for_loss = labels.clone()
        labels_for_loss[
            labels_for_loss == tokenizer.pad_token_id
        ] = -100

        with torch.no_grad():

            # Teacher-forced loss
            outputs = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                labels=labels_for_loss
            )

            sample_loss = outputs.loss.item()

            valid_tokens = (
                labels_for_loss != -100
            ).sum().item()

            total_loss += sample_loss * valid_tokens
            total_target_tokens += valid_tokens

            # Actual response generation
            generated_ids = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                forced_bos_token_id=forced_bos_id,
                max_new_tokens=MAX_NEW_TOKENS,
                num_beams=NUM_BEAMS,
                no_repeat_ngram_size=3,
                repetition_penalty=1.2,
                early_stopping=True
            )

        generated = tokenizer.decode(
            generated_ids[0],
            skip_special_tokens=True
        ).strip()

        score = rouge_l(reference, generated)

        generated_responses.append(generated)
        rouge_scores.append(score)

        result = {
            "conversation_id": sample["conversation_id"],
            "context": source,
            "reference": reference,
            "generated": generated,
            "rouge_l": score,
            "teacher_forced_loss": sample_loss
        }

        results.append(result)

        if index % 10 == 0 or index == 1:
            print(
                f"Evaluated {index}/{len(samples)} samples"
            )

        if index <= 10:
            print(f"\nSample {index}")
            print(f"Context: {source}")
            print(f"Reference: {reference}")
            print(f"Generated: {generated}")
            print(f"ROUGE-L: {score:.4f}")
            print("-" * 65)

    # ========================================================
    # FINAL METRICS
    # ========================================================

    test_loss = total_loss / total_target_tokens

    perplexity = (
        math.exp(test_loss)
        if test_loss < 700 else float("inf")
    )

    average_rouge = (
        sum(rouge_scores) / len(rouge_scores)
    )

    distinct_1, distinct_2 = calculate_diversity(
        generated_responses
    )

    repetition_rate = calculate_repetition_rate(
        generated_responses
    )

    empty_responses = sum(
        1 for response in generated_responses
        if not response.strip()
    )

    average_response_length = sum(
        len(tokenize_words(response))
        for response in generated_responses
    ) / len(generated_responses)

    summary = {
        "model": BASE_MODEL,
        "adapter": str(ADAPTER_PATH),
        "dataset": "DailyDialog",
        "num_samples": len(samples),
        "random_seed": RANDOM_SEED,
        "test_loss": test_loss,
        "perplexity": perplexity,
        "average_rouge_l": average_rouge,
        "distinct_1": distinct_1,
        "distinct_2": distinct_2,
        "repetition_rate": repetition_rate,
        "empty_responses": empty_responses,
        "average_generated_response_length_words":
            average_response_length
    }

    # Save individual results
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        for result in results:
            file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    # Save summary
    with open(SUMMARY_FILE, "w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4
        )

    # ========================================================
    # PRINT SUMMARY
    # ========================================================

    print("\n")
    print("=" * 65)
    print("FINAL ENGLISH EVALUATION RESULTS")
    print("=" * 65)

    for key, value in summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nFiles saved:")
    print(f"Detailed results: {OUTPUT_FILE}")
    print(f"Summary: {SUMMARY_FILE}")

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    evaluate()

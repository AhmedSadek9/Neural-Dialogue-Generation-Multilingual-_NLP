
import gc
import json
import random
from pathlib import Path

import torch
from transformers import MBart50Tokenizer, MBartForConditionalGeneration
from peft import PeftModel


# ============================================================
# Configuration
# ============================================================

MODEL_NAME = "facebook/mbart-large-50"

ADAPTER_PATH = Path(
    "checkpoints/mbart50_ar_full_training/best_adapter"
)

VALIDATION_PATH = Path(
    "data/processed/AEConvs_standardized/validation.jsonl"
)

OUTPUT_PATH = Path(
    "checkpoints/mbart50_ar_full_training/"
    "base_vs_lora_comparison.json"
)

LANGUAGE = "ar_AR"
MAX_SOURCE_LENGTH = 384
MAX_NEW_TOKENS = 80
NUM_SAMPLES = 10
SEED = 42


# ============================================================
# Dataset
# ============================================================

def load_samples():
    samples = []

    with VALIDATION_PATH.open("r", encoding="utf-8") as file:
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

    random.seed(SEED)
    selected = random.sample(
        samples,
        min(NUM_SAMPLES, len(samples))
    )

    print(f"Selected {len(selected)} validation samples.")
    return selected


# ============================================================
# Model Loading
# ============================================================

def load_tokenizer():
    tokenizer = MBart50Tokenizer.from_pretrained(MODEL_NAME)
    tokenizer.src_lang = LANGUAGE
    tokenizer.tgt_lang = LANGUAGE
    return tokenizer


def load_model(with_adapter=False):
    model = MBartForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True
    )

    language_id = tokenizer.lang_code_to_id[LANGUAGE]
    model.generation_config.forced_bos_token_id = language_id

    if with_adapter:
        print("Attaching trained LoRA adapter...")
        model = PeftModel.from_pretrained(
            model,
            str(ADAPTER_PATH)
        )

    model.to(device)
    model.eval()

    return model


# ============================================================
# Generation
# ============================================================

def generate_response(model, context):
    encoded = tokenizer(
        context,
        max_length=MAX_SOURCE_LENGTH,
        truncation=True,
        return_tensors="pt"
    )

    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    with torch.inference_mode():
        generated_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=1,
            do_sample=False,
            forced_bos_token_id=tokenizer.lang_code_to_id[LANGUAGE]
        )

    return tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True
    )


# ============================================================
# Main
# ============================================================

def main():
    global tokenizer, device

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if not ADAPTER_PATH.exists():
        raise FileNotFoundError(
            f"Adapter not found: {ADAPTER_PATH}"
        )

    device = torch.device("cuda")

    print("=" * 70)
    print("mBART Base vs LoRA Generation Comparison")
    print("=" * 70)
    print("GPU:", torch.cuda.get_device_name(0))

    tokenizer = load_tokenizer()
    samples = load_samples()

    results = []

    # --------------------------------------------------------
    # 1. Base model
    # --------------------------------------------------------

    print("\nLoading BASE model...")
    base_model = load_model(with_adapter=False)

    print("\nGenerating BASE responses...")

    for index, sample in enumerate(samples, start=1):
        print(f"Base sample {index}/{len(samples)}")

        generated = generate_response(
            base_model,
            sample["context"]
        )

        results.append({
            "sample_id": index,
            "context": sample["context"],
            "reference": sample["reference"],
            "base_generation": generated
        })

    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # 2. Fine-tuned model
    # --------------------------------------------------------

    print("\nLoading BASE model with LoRA adapter...")
    lora_model = load_model(with_adapter=True)

    print("\nGenerating LoRA responses...")

    for index, sample in enumerate(samples, start=1):
        print(f"LoRA sample {index}/{len(samples)}")

        generated = generate_response(
            lora_model,
            sample["context"]
        )

        results[index - 1]["lora_generation"] = generated

    del lora_model
    gc.collect()
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # 3. Save results
    # --------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "model": MODEL_NAME,
                "adapter": str(ADAPTER_PATH),
                "language": LANGUAGE,
                "generation": {
                    "method": "greedy",
                    "num_beams": 1,
                    "do_sample": False,
                    "max_new_tokens": MAX_NEW_TOKENS
                },
                "seed": SEED,
                "samples": results
            },
            file,
            ensure_ascii=False,
            indent=4
        )

    # --------------------------------------------------------
    # 4. Print comparison
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("COMPARISON RESULTS")
    print("=" * 70)

    for item in results:
        print(f"\nSAMPLE {item['sample_id']}")
        print("-" * 70)
        print("CONTEXT:")
        print(item["context"])

        print("\nREFERENCE:")
        print(item["reference"])

        print("\nBASE MODEL:")
        print(item["base_generation"])

        print("\nLoRA MODEL:")
        print(item["lora_generation"])

    print("\n" + "=" * 70)
    print("COMPARISON COMPLETED")
    print("Results saved to:", OUTPUT_PATH)
    print("=" * 70)


if __name__ == "__main__":
    main()

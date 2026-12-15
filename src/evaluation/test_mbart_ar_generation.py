
import json
import random
from pathlib import Path

import torch
from transformers import MBart50Tokenizer, MBartForConditionalGeneration
from peft import PeftModel


MODEL_NAME = "facebook/mbart-large-50"

ADAPTER_PATH = Path(
    "checkpoints/mbart50_ar_full_training/best_adapter"
)

VALIDATION_PATH = Path(
    "data/processed/AEConvs_standardized/validation.jsonl"
)

OUTPUT_PATH = Path(
    "checkpoints/mbart50_ar_full_training/"
    "validation_generation_results.json"
)

LANGUAGE = "ar_AR"

NUM_SAMPLES = 10

MAX_SOURCE_LENGTH = 384
MAX_NEW_TOKENS = 80

SEED = 42


def load_validation_samples(path):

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
            f"Expected at least {NUM_SAMPLES} samples, "
            f"found {len(samples)}"
        )

    random.seed(SEED)

    return random.sample(samples, NUM_SAMPLES)


def main():

    print("=" * 65)
    print("mBART-50 Arabic Generation Evaluation")
    print("FULL TRAINING - VALIDATION SET")
    print("=" * 65)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if not ADAPTER_PATH.exists():
        raise FileNotFoundError(
            f"Adapter not found: {ADAPTER_PATH}"
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("GPU:", torch.cuda.get_device_name(0))

    # -----------------------------------------------------
    # Load validation samples
    # -----------------------------------------------------

    print("\nLoading validation samples...")

    samples = load_validation_samples(
        VALIDATION_PATH
    )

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

    # -----------------------------------------------------
    # Load base model
    # -----------------------------------------------------

    print("\nLoading base model...")

    base_model = MBartForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True
    )

    # Force Arabic output
    language_id = tokenizer.lang_code_to_id[LANGUAGE]

    base_model.generation_config.forced_bos_token_id = (
        language_id
    )

    # -----------------------------------------------------
    # Load trained adapter
    # -----------------------------------------------------

    print("\nLoading best trained LoRA adapter...")

    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_PATH)
    )

    model.to("cuda")
    model.eval()

    # -----------------------------------------------------
    # Generate responses
    # -----------------------------------------------------

    print("\nGenerating responses...\n")

    results = []

    for index, sample in enumerate(
        samples,
        start=1
    ):

        inputs = tokenizer(
            sample["context"],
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
                num_beams=4,
                do_sample=False,
                no_repeat_ngram_size=3,
                early_stopping=True,
                forced_bos_token_id=language_id
            )

        generated_response = tokenizer.decode(
            generated_ids[0],
            skip_special_tokens=True
        ).strip()

        result = {
            "context": sample["context"],
            "reference": sample["reference"],
            "generated": generated_response
        }

        results.append(result)

        print("=" * 65)
        print(f"SAMPLE {index}")
        print("-" * 65)

        print("CONTEXT:")
        print(sample["context"])

        print("\nREFERENCE RESPONSE:")
        print(sample["reference"])

        print("\nGENERATED RESPONSE:")
        print(generated_response)

        print()

    # -----------------------------------------------------
    # Save results
    # -----------------------------------------------------

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("=" * 65)
    print("VALIDATION GENERATION EVALUATION COMPLETED")
    print("Samples evaluated:", len(results))
    print("Results saved to:", OUTPUT_PATH)
    print("=" * 65)


if __name__ == "__main__":
    main()

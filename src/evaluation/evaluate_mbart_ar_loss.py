
import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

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

TRAIN_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "AEConvs_standardized"
    / "train.jsonl"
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
    / "loss_evaluation_results.json"
)

LANGUAGE = "ar_AR"

MAX_SOURCE_LENGTH = 384
MAX_TARGET_LENGTH = 128

NUM_SAMPLES = 200
BATCH_SIZE = 1

SEED = 42


# =========================================================
# Reproducibility
# =========================================================

def set_seed(seed):

    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================================================
# Dataset
# =========================================================

class DialogueDataset(Dataset):

    def __init__(self, file_path, num_samples, seed):

        self.samples = []

        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {file_path}"
            )

        with file_path.open(
            "r",
            encoding="utf-8"
        ) as file:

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

                    self.samples.append({
                        "source": context_text,
                        "target": response
                    })

        if len(self.samples) < num_samples:
            raise ValueError(
                f"Expected {num_samples} samples, "
                f"found {len(self.samples)}"
            )

        # Select a reproducible subset.
        rng = random.Random(seed)

        self.samples = rng.sample(
            self.samples,
            num_samples
        )

        print(
            f"Selected {len(self.samples)} samples "
            f"from {file_path.name}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


# =========================================================
# Collator - Same as training
# =========================================================

class DialogueCollator:

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):

        sources = [
            item["source"] for item in batch
        ]

        targets = [
            item["target"] for item in batch
        ]

        source_encoding = self.tokenizer(
            sources,
            max_length=MAX_SOURCE_LENGTH,
            truncation=True,
            padding=True,
            return_tensors="pt"
        )

        target_encoding = self.tokenizer(
            text_target=targets,
            max_length=MAX_TARGET_LENGTH,
            truncation=True,
            padding=True,
            return_tensors="pt"
        )

        labels = target_encoding["input_ids"].clone()

        labels[
            labels == self.tokenizer.pad_token_id
        ] = -100

        return {
            "input_ids": source_encoding["input_ids"],
            "attention_mask": source_encoding["attention_mask"],
            "labels": labels
        }


# =========================================================
# Load model
# =========================================================

def load_model(device):

    print("\nLoading tokenizer...")

    tokenizer = MBart50Tokenizer.from_pretrained(
        MODEL_NAME
    )

    tokenizer.src_lang = LANGUAGE
    tokenizer.tgt_lang = LANGUAGE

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

    model.to(device)
    model.eval()

    return tokenizer, model


# =========================================================
# Teacher-forced evaluation
# =========================================================

def evaluate_split(
    model,
    dataloader,
    device,
    tokenizer,
    split_name
):

    model.eval()

    total_nll = 0.0
    total_tokens = 0

    correct_tokens = 0
    accuracy_tokens = 0

    language_id = tokenizer.lang_code_to_id[LANGUAGE]
    eos_id = tokenizer.eos_token_id

    print("\nEvaluating:", split_name)

    with torch.inference_mode():

        for step, batch in enumerate(
            dataloader,
            start=1
        ):

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            logits = outputs.logits

            # Ignore padding positions.
            valid_mask = labels != -100

            valid_token_count = valid_mask.sum().item()

            # Accumulate token-level negative log likelihood.
            total_nll += (
                outputs.loss.item() * valid_token_count
            )

            total_tokens += valid_token_count

            # Token accuracy, excluding language ID and EOS.
            accuracy_mask = (
                valid_mask
                & (labels != language_id)
                & (labels != eos_id)
            )

            predictions = logits.argmax(dim=-1)

            correct_tokens += (
                (predictions == labels)
                & accuracy_mask
            ).sum().item()

            accuracy_tokens += accuracy_mask.sum().item()

            if step % 50 == 0:
                print(
                    f"{split_name}: "
                    f"{step}/{len(dataloader)} batches completed"
                )

    if total_tokens == 0:
        raise RuntimeError(
            f"No valid target tokens in {split_name}"
        )

    average_loss = total_nll / total_tokens

    token_accuracy = (
        correct_tokens / accuracy_tokens
        if accuracy_tokens > 0
        else 0.0
    )

    perplexity = torch.exp(
        torch.tensor(average_loss, dtype=torch.float64)
    ).item()

    return {
        "split": split_name,
        "samples": len(dataloader.dataset),
        "target_tokens": total_tokens,
        "average_token_loss": average_loss,
        "perplexity": perplexity,
        "token_accuracy": token_accuracy,
        "correct_tokens": correct_tokens,
        "accuracy_tokens": accuracy_tokens
    }


# =========================================================
# Main
# =========================================================

def main():

    set_seed(SEED)

    print("=" * 65)
    print("mBART-50 Arabic Teacher-Forced Evaluation")
    print("=" * 65)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available."
        )

    if not ADAPTER_PATH.exists():
        raise FileNotFoundError(
            f"Adapter not found: {ADAPTER_PATH}"
        )

    device = torch.device("cuda")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Samples per split:", NUM_SAMPLES)

    # -----------------------------------------------------
    # Load datasets
    # -----------------------------------------------------

    print("\nLoading datasets...")

    train_dataset = DialogueDataset(
        TRAIN_PATH,
        NUM_SAMPLES,
        SEED
    )

    validation_dataset = DialogueDataset(
        VALIDATION_PATH,
        NUM_SAMPLES,
        SEED
    )

    # -----------------------------------------------------
    # Load tokenizer and model
    # -----------------------------------------------------

    tokenizer, model = load_model(device)

    collator = DialogueCollator(tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        num_workers=0
    )

    # -----------------------------------------------------
    # Evaluate both splits
    # -----------------------------------------------------

    train_results = evaluate_split(
        model,
        train_loader,
        device,
        tokenizer,
        "Training"
    )

    validation_results = evaluate_split(
        model,
        validation_loader,
        device,
        tokenizer,
        "Validation"
    )

    # -----------------------------------------------------
    # Display results
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("FINAL RESULTS")
    print("=" * 65)

    for result in [
        train_results,
        validation_results
    ]:

        print(f"\n{result['split']} Set")
        print("-" * 45)

        print(
            f"Samples: {result['samples']}"
        )

        print(
            f"Target tokens: {result['target_tokens']}"
        )

        print(
            f"Average token loss: "
            f"{result['average_token_loss']:.4f}"
        )

        print(
            f"Perplexity: "
            f"{result['perplexity']:.4f}"
        )

        print(
            f"Token accuracy: "
            f"{result['token_accuracy']:.2%}"
        )

    # -----------------------------------------------------
    # Save results
    # -----------------------------------------------------

    output = {
        "model": MODEL_NAME,
        "adapter": str(ADAPTER_PATH),
        "language": LANGUAGE,
        "samples_per_split": NUM_SAMPLES,
        "seed": SEED,
        "training": train_results,
        "validation": validation_results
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

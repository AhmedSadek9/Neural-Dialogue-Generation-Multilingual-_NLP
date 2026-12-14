
import csv
import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from transformers import (
    MBart50Tokenizer,
    MBartForConditionalGeneration,
    get_linear_schedule_with_warmup,
)

from peft import LoraConfig, TaskType, get_peft_model


# =========================================================
# Configuration
# =========================================================

MODEL_NAME = "facebook/mbart-large-50"

TRAIN_PATH = Path(
    "data/processed/AEConvs_standardized/train.jsonl"
)

VALIDATION_PATH = Path(
    "data/processed/AEConvs_standardized/validation.jsonl"
)

OUTPUT_DIR = Path(
    "checkpoints/mbart50_ar_full_training"
)

LOG_PATH = OUTPUT_DIR / "training_log.csv"

LANGUAGE = "ar_AR"

MAX_SOURCE_LENGTH = 384
MAX_TARGET_LENGTH = 128

BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8

EPOCHS = 3

LEARNING_RATE = 1e-4
WARMUP_RATIO = 0.05

VALIDATION_BATCH_SIZE = 1

LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

SEED = 42


# =========================================================
# Reproducibility
# =========================================================

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================================================
# Dataset
# =========================================================

class DialogueDataset(Dataset):

    def __init__(self, file_path):

        self.samples = []

        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {file_path}"
            )

        with file_path.open("r", encoding="utf-8") as file:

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

        if not self.samples:
            raise ValueError(
                f"No valid samples found in {file_path}"
            )

        print(
            f"Loaded {len(self.samples)} samples "
            f"from {file_path}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


# =========================================================
# Collator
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
# Validation
# =========================================================

def evaluate(model, dataloader, device):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.inference_mode():

        for batch in dataloader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite validation loss: {loss.item()}"
                )

            batch_size = input_ids.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError("Validation dataset is empty.")

    model.train()

    return total_loss / total_samples


# =========================================================
# Training
# =========================================================

def main():

    set_seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            f"Output directory already contains files: {OUTPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")

    print("=" * 70)
    print("mBART-50 Arabic Full Fine-Tuning with LoRA")
    print("=" * 70)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Gradient accumulation:", GRADIENT_ACCUMULATION_STEPS)
    print(
        "Effective batch size:",
        BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS
    )

    # -----------------------------------------------------
    # Load datasets
    # -----------------------------------------------------

    print("\nLoading datasets...")

    train_dataset = DialogueDataset(TRAIN_PATH)
    validation_dataset = DialogueDataset(VALIDATION_PATH)

    collator = None

    # -----------------------------------------------------
    # Tokenizer
    # -----------------------------------------------------

    print("\nLoading tokenizer...")

    tokenizer = MBart50Tokenizer.from_pretrained(MODEL_NAME)

    tokenizer.src_lang = LANGUAGE
    tokenizer.tgt_lang = LANGUAGE

    collator = DialogueCollator(tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collator,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=VALIDATION_BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        num_workers=0
    )

    # -----------------------------------------------------
    # Model
    # -----------------------------------------------------

    print("\nLoading pretrained mBART-50...")

    model = MBartForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True
    )

    language_id = tokenizer.lang_code_to_id[LANGUAGE]

    model.config.use_cache = False
    model.generation_config.forced_bos_token_id = language_id

    # -----------------------------------------------------
    # LoRA
    # -----------------------------------------------------

    print("\nApplying LoRA...")

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "v_proj"],
        bias="none"
    )

    model = get_peft_model(model, lora_config)

    model.gradient_checkpointing_enable()

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    model.to(device)

    model.print_trainable_parameters()

    # -----------------------------------------------------
    # Optimizer
    # -----------------------------------------------------

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=LEARNING_RATE
    )

    # -----------------------------------------------------
    # Scheduler
    # -----------------------------------------------------

    updates_per_epoch = (
        len(train_loader) // GRADIENT_ACCUMULATION_STEPS
    )

    total_training_steps = updates_per_epoch * EPOCHS

    warmup_steps = int(
        total_training_steps * WARMUP_RATIO
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps
    )

    print("\nTraining configuration:")
    print("Updates per epoch:", updates_per_epoch)
    print("Total optimizer steps:", total_training_steps)
    print("Warmup steps:", warmup_steps)

    # -----------------------------------------------------
    # Training log
    # -----------------------------------------------------

    with LOG_PATH.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "epoch",
            "training_loss",
            "validation_loss",
            "learning_rate",
            "gpu_peak_gb"
        ])

    # -----------------------------------------------------
    # Training loop
    # -----------------------------------------------------

    best_validation_loss = float("inf")
    global_step = 0

    torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, EPOCHS + 1):

        print("\n" + "=" * 70)
        print(f"STARTING EPOCH {epoch}/{EPOCHS}")
        print("=" * 70)

        model.train()

        optimizer.zero_grad(set_to_none=True)

        accumulated_loss = 0.0
        epoch_loss = 0.0
        micro_step = 0

        for batch_index, batch in enumerate(
            train_loader,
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

            loss = outputs.loss

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss at "
                    f"epoch {epoch}, batch {batch_index}"
                )

            raw_loss = loss.item()

            epoch_loss += raw_loss
            accumulated_loss += raw_loss

            (loss / GRADIENT_ACCUMULATION_STEPS).backward()

            del outputs, loss
            del input_ids, attention_mask, labels

            micro_step += 1

            if micro_step == GRADIENT_ACCUMULATION_STEPS:

                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    max_norm=1.0
                )

                optimizer.step()
                scheduler.step()

                optimizer.zero_grad(set_to_none=True)

                global_step += 1

                average_loss = (
                    accumulated_loss /
                    GRADIENT_ACCUMULATION_STEPS
                )

                accumulated_loss = 0.0
                micro_step = 0

                if global_step % 50 == 0:

                    print(
                        f"Epoch {epoch}/{EPOCHS} "
                        f"| Step {global_step}/{total_training_steps} "
                        f"| Loss: {average_loss:.4f} "
                        f"| LR: {scheduler.get_last_lr()[0]:.7f}"
                    )

        # -------------------------------------------------
        # Handle incomplete accumulation at epoch end
        # -------------------------------------------------

        if micro_step > 0:

            scale = (
                GRADIENT_ACCUMULATION_STEPS / micro_step
            )

            for parameter in trainable_parameters:

                if parameter.grad is not None:
                    parameter.grad.mul_(scale)

            torch.nn.utils.clip_grad_norm_(
                trainable_parameters,
                max_norm=1.0
            )

            optimizer.step()
            scheduler.step()

            optimizer.zero_grad(set_to_none=True)

            global_step += 1

        average_training_loss = (
            epoch_loss / len(train_loader)
        )

        # -------------------------------------------------
        # Validation
        # -------------------------------------------------

        print(f"\nEvaluating epoch {epoch}...")

        validation_loss = evaluate(
            model,
            validation_loader,
            device
        )

        gpu_peak = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 3)
        )

        current_lr = scheduler.get_last_lr()[0]

        print("\n" + "-" * 70)
        print(f"EPOCH {epoch} RESULTS")
        print("-" * 70)

        print(
            f"Training Loss: {average_training_loss:.4f}"
        )

        print(
            f"Validation Loss: {validation_loss:.4f}"
        )

        print(
            f"GPU Peak Memory: {gpu_peak:.2f} GB"
        )

        print("-" * 70)

        # -------------------------------------------------
        # Save log
        # -------------------------------------------------

        with LOG_PATH.open(
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                epoch,
                round(average_training_loss, 6),
                round(validation_loss, 6),
                round(current_lr, 8),
                round(gpu_peak, 3)
            ])

        # -------------------------------------------------
        # Save best adapter
        # -------------------------------------------------

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            best_dir = OUTPUT_DIR / "best_adapter"

            best_dir.mkdir(parents=True, exist_ok=True)

            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

            print("\nNew best adapter saved:")
            print(best_dir)

        else:

            print("\nNo improvement in validation loss.")

    # -----------------------------------------------------
    # Finish
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("FULL ARABIC TRAINING COMPLETED")
    print("=" * 70)

    print("Total optimizer steps:", global_step)

    print(
        "Best validation loss:",
        round(best_validation_loss, 4)
    )

    print("Training log:", LOG_PATH)

    print(
        "Best adapter:",
        OUTPUT_DIR / "best_adapter"
    )

    print(
        "Peak GPU memory:",
        round(
            torch.cuda.max_memory_allocated() / (1024 ** 3),
            2
        ),
        "GB"
    )

    print("\nOriginal pilot and diagnostic adapters were not modified.")


if __name__ == "__main__":
    main()

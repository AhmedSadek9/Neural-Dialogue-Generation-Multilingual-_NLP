
import json
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader

from transformers import (
    MBart50Tokenizer,
    MBartForConditionalGeneration
)

from peft import LoraConfig, TaskType, get_peft_model


MODEL_NAME = "facebook/mbart-large-50"
DATA_PATH = Path("data/processed/DailyDialog_standardized/train.jsonl")

LANGUAGE = "en_XX"
MAX_SOURCE_LENGTH = 384
MAX_TARGET_LENGTH = 128

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class DialogueDataset(Dataset):

    def __init__(self, path, limit=4):
        self.samples = []

        with path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue

                item = json.loads(line)

                context = item["context"]
                response = item["response"]

                if isinstance(response, dict):
                    response = response["text"]

                source = "\n".join(
                    f'{turn["role"]}: {turn["text"]}'
                    for turn in context
                )

                if source.strip() and response.strip():
                    self.samples.append({
                        "source": source,
                        "target": response
                    })

                if len(self.samples) == limit:
                    break

        if not self.samples:
            raise ValueError("No valid English samples found.")

        print("Loaded samples:", len(self.samples))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def main():

    print("=" * 65)
    print("mBART English Training Smoke Test")
    print("=" * 65)

    if DEVICE == "cpu":
        raise RuntimeError("CUDA is not available.")

    print("GPU:", torch.cuda.get_device_name(0))

    print("\nLoading dataset...")
    dataset = DialogueDataset(DATA_PATH, limit=4)

    print("\nLoading tokenizer...")
    tokenizer = MBart50Tokenizer.from_pretrained(MODEL_NAME)
    tokenizer.src_lang = LANGUAGE
    tokenizer.tgt_lang = LANGUAGE

    def collate_fn(batch):

        sources = [item["source"] for item in batch]
        targets = [item["target"] for item in batch]

        source_encoding = tokenizer(
            sources,
            max_length=MAX_SOURCE_LENGTH,
            truncation=True,
            padding=True,
            return_tensors="pt"
        )

        target_encoding = tokenizer(
            text_target=targets,
            max_length=MAX_TARGET_LENGTH,
            truncation=True,
            padding=True,
            return_tensors="pt"
        )

        labels = target_encoding["input_ids"].clone()
        labels[labels == tokenizer.pad_token_id] = -100

        return {
            "input_ids": source_encoding["input_ids"],
            "attention_mask": source_encoding["attention_mask"],
            "labels": labels
        }

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )

    print("\nLoading pretrained mBART...")
    model = MBartForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True
    )

    model.config.use_cache = False

    print("\nApplying LoRA...")

    config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none"
    )

    model = get_peft_model(model, config)

    model.gradient_checkpointing_enable()

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    model.to(DEVICE)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [
            p for p in model.parameters()
            if p.requires_grad
        ],
        lr=1e-4
    )

    print("\nStarting 4 English micro-batches...")

    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0

    for index, batch in enumerate(loader, start=1):

        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss detected.")

        (loss / 4).backward()

        total_loss += loss.item()

        print(
            f"Sample {index}/4 | Loss: {loss.item():.4f}"
        )

        del outputs, loss
        del input_ids, attention_mask, labels

    print("\nApplying optimizer step...")

    torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad],
        max_norm=1.0
    )

    optimizer.step()

    print("\n" + "=" * 65)
    print("ENGLISH SMOKE TEST RESULTS")
    print("=" * 65)

    print("Average loss:", round(total_loss / 4, 4))
    print("Optimizer step: SUCCESS")
    print(
        "GPU peak allocated:",
        round(
            torch.cuda.max_memory_allocated() / (1024 ** 3),
            2
        ),
        "GB"
    )

    print("\nSUCCESS: English training smoke test completed.")
    print("No checkpoint was saved.")


if __name__ == "__main__":
    main()

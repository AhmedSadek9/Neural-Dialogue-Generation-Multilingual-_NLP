# Multilingual Neural Dialogue Generation
## Model 3 – Pretrained Seq2Seq Transformer

### 1. Project Overview

This project focuses on multilingual neural dialogue generation using a pretrained Sequence-to-Sequence Transformer.

Model 3 uses **Facebook mBART-50 Large** (`facebook/mbart-large-50`) and applies Parameter-Efficient Fine-Tuning (PEFT) with LoRA adapters.

The model supports two languages:

- Arabic
- English

Each language has its own fine-tuned adapter to generate a response in the same language as the input.

### 2. Model Architecture

**Base Model:** `facebook/mbart-large-50`

**Fine-Tuning Method:** LoRA (Low-Rank Adaptation)

**Target Modules:**
- `q_proj`
- `v_proj`

**LoRA Configuration:**
- Rank (r): 8
- Alpha: 16
- Dropout: 0.05

The Arabic and English adapters were trained independently using the same pretrained base model.

### 3. Datasets

The project currently uses two processed conversational datasets.

| Language | Dataset | Training Samples | Validation Samples | Test Samples |
|---|---|---:|---:|---:|
| Arabic | AEConvs | 7,920 | 973 | 976 |
| English | DailyDialog | 39,337 | 3,535 | 3,456 |

**Data organization:**

Each standardized JSONL record contains:

- `conversation_id`
- `context`
- `response`
- `language`

The data is split into training, validation, and testing sets.

The conversation-based split is designed to prevent conversations from appearing across multiple splits.

### 4. Project Structure

```text
Toqa_Model3_Handoff/
│
├── checkpoints/
│   ├── mbart50_ar_full_training/
│   │   └── best_adapter/
│   │
│   └── mbart50_en_full_training/
│       └── best_adapter/
│
├── data/
│   └── processed/
│       ├── AEConvs_standardized/
│       │   ├── train.jsonl
│       │   ├── validation.jsonl
│       │   └── test.jsonl
│       │
│       └── DailyDialog_standardized/
│           ├── train.jsonl
│           ├── validation.jsonl
│           └── test.jsonl
│
├── evaluation/
│   ├── mbart50_arabic/
│   └── mbart50_english/
│
├── src/
│   ├── training/
│   │   ├── train_mbart_ar_full.py
│   │   ├── train_mbart_en_full.py
│   │   ├── evaluate_mbart_ar.py
│   │   ├── evaluate_mbart_en.py
│   │   └── smoke_test_mbart_en.py
│   │
│   └── evaluation/
│       ├── compare_mbart_base_vs_lora.py
│       ├── compare_mbart_decoding.py
│       ├── evaluate_mbart_ar_quality.py
│       └── evaluate_mbart_ar_loss.py
│
├── requirements.txt
└── README.md
```

*Note: This is the intended handoff structure. Include only files that actually exist in the final ZIP.*

### 5. Training Configuration

The two language adapters were fine-tuned independently.

| Parameter | Arabic | English |
|---|---:|---:|
| Epochs | 3 | 3 |
| Batch Size | 1 | 1 |
| Gradient Accumulation | 8 | 8 |
| Effective Batch Size | 8 | 8 |
| Maximum Source Length | 384 | 384 |
| Maximum Target Length | 128 | 128 |
| Learning Rate | 1e-4 | 1e-4 |
| LoRA Rank | 8 | 8 |
| LoRA Alpha | 16 | 16 |
| LoRA Dropout | 0.05 | 0.05 |

### 6. Training Results

#### Arabic Adapter

- Best validation loss: **3.3460**
- Test loss: **3.5328**
- Test perplexity: **34.2185**
- Average ROUGE-L: **0.0443**
- Distinct-1: **0.2966**
- Distinct-2: **0.4920**

#### English Adapter

- Best validation loss: **2.0460**
- Test loss: **2.2641**
- Test perplexity: **9.6223**
- Average ROUGE-L: **0.1438**
- Distinct-1: **0.2697**
- Distinct-2: **0.5481**

The results indicate that both adapters can generate responses, but response relevance and diversity still have room for improvement.

**Important:** Arabic and English scores should not be interpreted as a direct language comparison because they were evaluated on different datasets.

### 7. Installation

Create and activate a Python virtual environment.

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch should be installed with a build compatible with the machine's CUDA setup if GPU acceleration is required.

### 8. Pretrained Model and Adapters

The base model is:

`facebook/mbart-large-50`

The base model is not included in this ZIP because of its size.

It will be downloaded from Hugging Face when required by the training or inference code.

The handoff includes the fine-tuned LoRA adapters:

- Arabic: `checkpoints/mbart50_ar_full_training/best_adapter/`
- English: `checkpoints/mbart50_en_full_training/best_adapter/`

Both adapter directories should contain their adapter configuration and trained adapter weights.

### 9. Important Notes for Team Members

- Use the matching tokenizer and language codes for mBART-50.
- Arabic source and target language code: `ar_AR`.
- English source and target language code: `en_XX`.
- Keep Arabic input/output monolingual.
- Keep English input/output monolingual.
- The Arabic and English adapters are separate.
- The base model must be downloaded before loading an adapter.
- The processed datasets can also be reused by Models 1 and 2 for comparison, subject to confirmation of the final dataset requirements.

### 10. Handoff Scope

This package contains Model 3's training scripts, evaluation scripts, processed datasets, evaluation outputs, and fine-tuned adapters.

Models 1 and 2 are not included in this package. They are to be implemented separately by the other team members.

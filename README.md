# Anees Dataset v1.0 — Team Handover

**Project:** Multilingual Neural Dialogue Generation (NLP Final Project — Option 2)  
**Prepared by:** Hana — Shared Dataset & Seq2Seq Model  
**Dataset version:** 1.0 (frozen December 6, 2026)  
**README updated:** December 7, 2026  
**Scope:** Internal academic use, model training and team sharing only; public redistribution not confirmed.

This package is the shared data baseline for the three dialogue generation models. It contains the fixed training, validation and test splits and a common 1,000-example final generation benchmark. The task is **same-language, context-aware next-response generation in Arabic and English**, not translation or response classification.

> **Start here:** Extract the ZIP, verify the four JSONL file hashes, use only the training and validation splits during development, and keep the test split and benchmark untouched until your model and decoding settings are finalized.

## 1. Package contents

```text
Anees_Dataset_v1.0/
├── README.md
├── anees_v1/
│   ├── train.jsonl
│   ├── validation.jsonl
│   ├── test.jsonl
│   ├── dataset_metadata.json
│   ├── extraction_summary.csv
│   └── final_sample_summary.csv
└── test_generation_benchmark.jsonl
```

| File | Purpose |
|---|---|
| `train.jsonl` | Fit model weights and any newly trained tokenizer. |
| `validation.jsonl` | Monitor training, tune hyperparameters, select checkpoints and decoding settings. |
| `test.jsonl` | Full held-out final evaluation, including token loss and perplexity where applicable. |
| `dataset_metadata.json` | Dataset version, freeze information, recorded integrity hashes and permission status. |
| `extraction_summary.csv` | Context–response extraction and deduplication statistics. |
| `final_sample_summary.csv` | Final sample counts and language/split summaries. |
| `test_generation_benchmark.jsonl` | Fixed subset of the test split for cross-model generation evaluation. **Not extra training data.** |

The three main JSONL files total approximately 295.37 MiB before compression. Keep the extracted package unchanged; write model-specific results in a separate directory. Raw data, embedding shards, Hana's tokenizer, model checkpoints, private review mapping and virtual environments are not required to use this dataset.

## 2. Dataset source and preparation

Source: [Anees dataset repository](https://github.com/aashrafh/anees-dataset). It combines DailyDialog, EmpatheticDialogues, PersonaChat and BlendedSkillTalk, with machine-translated Arabic versions. The Alexandria EG dataset was also investigated but was not selected as the primary dataset because its training subset was much smaller and conversations were shorter.

The preprocessing pipeline included structural validation, Unicode NFC and whitespace normalization, conversation-level duplicate removal, Arabic translation quality investigation, heuristic quality screening, multilingual semantic candidate retrieval, ordered turn-level similarity scoring, conservative semantic-risk quarantine, group-aware splitting and sample-level exact deduplication.

| Stage | Count |
|---|---:|
| Raw conversation records | 123,796 |
| After initial cleaning | 121,682 |
| After quality filtering | 120,956 |
| Retained conversation records after semantic-risk quarantine | 109,622 |
| Final unique context–response samples | 691,885 |

The leakage-screening pipeline used multilingual MiniLM embeddings, 928,854 candidate pairs and ordered turn-level similarity scoring. It mitigated detected within-language and cross-language risks. The implemented checks reported no crossing detected risk edges and no duplicate normalized sample fingerprints across the final files. These checks do **not** prove universal absence of semantic leakage or high quality of every response.

## 3. Frozen dataset statistics

| Split | Arabic (`ar`) | English (`en`) | Total | Share |
|---|---:|---:|---:|---:|
| Train | 271,421 | 277,327 | 548,748 | 79.31% |
| Validation | 33,567 | 34,143 | 67,710 | 9.79% |
| Test | 37,434 | 37,993 | 75,427 | 10.90% |
| **Total** | **342,422** | **349,463** | **691,885** | **100%** |

The split manifest retains 91,193 training, 9,215 validation and 9,214 test conversation records (109,622 total). Conversation records and extracted samples are different counting units. The dataset splitting seed was 42. Do not re-create an 80/10/10 split by randomly shuffling the JSONL rows: this can break conversation-level isolation and invalidate the common evaluation.

## 4. JSONL schema and model inputs

Every line is one UTF-8 JSON object. All four JSONL files use the same schema.

| Field | Type | Meaning |
|---|---|---|
| `sample_id` | string | Unique sample identifier; use it to join predictions and references. |
| `conversation_id` | string | Stable source conversation identifier. |
| `language` | string | `ar` (Arabic) or `en` (English). |
| `split` | string | `train`, `validation` or `test`. |
| `context` | list of strings | Zero to two earlier utterances, oldest first. |
| `input` | string | Current dialogue utterance, immediately before the target. |
| `response` | string | Reference next utterance (training target / evaluation reference). |
| `target_turn_index` | integer | Zero-based index of the target turn in the original conversation. |

Illustrative example (not a verified actual dataset row):

```json
{
  "sample_id": "en_train_100_turn_3",
  "conversation_id": "en_train_100",
  "language": "en",
  "split": "train",
  "context": ["Hello, how are you?", "I'm fine, thank you."],
  "input": "What are you doing today?",
  "response": "I'm studying for my exam.",
  "target_turn_index": 3
}
```

**Source = language conditioning + context + input; target = response.** The context window contains at most **two history turns plus the current input**, not three history turns. Empty context (`[]`) is valid. Preserve chronological order. The raw schema does not contain explicit speaker roles; do not invent fixed user/assistant identities for historical turns.

A possible serialization for a model trained from scratch is `<en> history_1 <sep> history_2 <sep> current_input <eos>`. A pretrained model may need a different native prompt format. Special tokens and this serialization are examples, not mandatory shared tokens. Keep `response` separate from the generation source. For causal models, construct the training sequence according to the architecture and explicitly mask prompt/padding tokens when reporting response-only loss. During inference, pass only the source; never supply the reference or future turns.

## 5. Quick start: verify and load the files

Python 3 is sufficient to verify and read the JSONL files. No Hugging Face download, embedding model, Hana-specific tokenizer or GPU is required for these steps.

### 5.1 Verify the frozen file hashes

Run from the extracted package root, or set `ROOT` to its path on your computer or Colab Drive. This reads file bytes without exposing test examples during development.

```python
from pathlib import Path
import hashlib

ROOT = Path(".")  # Extracted Anees_Dataset_v1.0 directory
DATA_DIR = ROOT / "anees_v1"
BENCHMARK = ROOT / "test_generation_benchmark.jsonl"

EXPECTED_HASHES = {
    DATA_DIR / "train.jsonl":
        "1c4962dd44f288fea9c0fad81ed81eb9f732e7b69a3b21d469ac1613b269ade7",
    DATA_DIR / "validation.jsonl":
        "20fb3a3803f7ffde51c6666ca7d88cc2a2c1ace2795328cb1c97490b5b0601fb",
    DATA_DIR / "test.jsonl":
        "2f109e8b29174c138241497c4ed0f0fc87df2ff4e1d86ff29dc32f2cd34562f2",
    BENCHMARK:
        "7b9caed82de0982372a9163c9e7c79c7105af220cfab8e7f3e9f8f562fa2317e",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


for path, expected in EXPECTED_HASHES.items():
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    print(f"{path.name}: PASS")
```

The expected values are the hashes recorded by Hana's freeze and benchmark runs. If a hash differs, stop and contact Hana for the correct copy. Do not modify the source file or expected hash to make the check pass. The metadata records the original three data hashes; the separate benchmark hash is documented above.

### 5.2 Load training and validation

```python
import json
from collections import Counter


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


# Load lazily when possible to reduce RAM usage.
train_rows = read_jsonl(DATA_DIR / "train.jsonl")
example = next(train_rows)
train_rows.close()

print(example["language"])
print(example["context"])
print(example["input"])
print(example["response"])

for split, expected in [
    ("train", {"ar": 271421, "en": 277327}),
    ("validation", {"ar": 33567, "en": 34143}),
]:
    counts = Counter(
        row["language"]
        for row in read_jsonl(DATA_DIR / f"{split}.jsonl")
    )
    assert counts == expected, (split, counts)
    print(split, counts)
```

You may convert data into model-specific tensors, Hugging Face Dataset objects, or token caches, but keep the original JSONL bytes and identifiers unchanged. Use streaming or batches if memory is limited.

## 6. Training and validation rules for all three models

| Team member | Responsibility |
|---|---|
| Hana | Shared data and Seq2Seq LSTM with additive attention. |
| Sadek | Transformer implemented from scratch. |
| Toqa | Fine-tuned pretrained Transformer. |
| Zenab | Generation/evaluation coordination and cross-model comparison. |
| Basmala | Application integration. |

1. Train on `train.jsonl` only. If a smaller development subset is necessary, sample from train reproducibly, save its IDs/seed and report the actual training size and language balance.
2. Use the appropriate tokenizer for your architecture. Newly fitted tokenizers and vocabularies must use only training data. Pretrained models may use their compatible pretrained tokenizers. Hana's 8,000-token BPE is not mandatory for other models.
3. Preserve language conditioning, the current input and available history. Document the context serialization, special tokens, maximum source/target lengths and truncation direction. Prefer retaining the current input and recent history when truncation is necessary.
4. Record architecture, parameter count, library versions, random seeds, optimizer, learning rate, batch size, epochs, training time and hardware. Save training/validation curves and best checkpoint. Document tuning trials and early-stopping policy, including whether early stopping actually triggered.
5. Choose model/checkpoint, hyperparameters and decoding settings using validation data only. If comparing a validation subset, record its IDs; do not present subset results as full-validation results.
6. Freeze the selected model, tokenizer and generation settings before accessing test examples or their reference responses. Save a configuration and checkpoint hash where practical.
7. Do not use `test.jsonl` or `test_generation_benchmark.jsonl` for training, fine-tuning, vocabulary fitting, prompt examples, checkpoint choice, decoding optimization or filtering difficult examples.

## 7. Shared final test generation benchmark

`test_generation_benchmark.jsonl` is a fixed, reproducibly sampled subset of the original `test.jsonl` (seed 2029, sorted candidates, 500 per language). It does not create a fourth split and must not be added to the 691,885 sample total.

| Language | Samples |
|---|---:|
| Arabic | 500 |
| English | 500 |
| **Total** | **1,000** |

Every model must generate **one prediction for each of the same 1,000 sample IDs** using its already-selected configuration. Do not regenerate a random test subset or replace examples. Evaluate token-level loss/perplexity on the full test split where applicable, and evaluate free-running generation on this shared benchmark. These are distinct evaluation procedures.

### 7.1 Run only after model selection is frozen

```python
benchmark_rows = list(read_jsonl(BENCHMARK))
assert len(benchmark_rows) == 1000
assert len({r["sample_id"] for r in benchmark_rows}) == 1000
assert Counter(r["language"] for r in benchmark_rows) == {
    "ar": 500, "en": 500
}
assert all(r["split"] == "test" for r in benchmark_rows)

# Verify benchmark rows exactly match their source test rows.
benchmark_lookup = {r["sample_id"]: r for r in benchmark_rows}
matched_ids = set()
for row in read_jsonl(DATA_DIR / "test.jsonl"):
    if row["sample_id"] in benchmark_lookup:
        assert row == benchmark_lookup[row["sample_id"]]
        matched_ids.add(row["sample_id"])
assert matched_ids == set(benchmark_lookup)
print("Shared test benchmark: PASS")
```

For each benchmark row, call your model's inference function with only `input`, `context` and `language`. Decode the generated continuation into plain text (no prompt echo, padding or special tokens). Keep one row per sample even if generation is empty or fails. Record failures explicitly; never silently drop or replace them.

### 7.2 Required prediction handover format

Save `test_generated_responses.csv` (UTF-8 or UTF-8 with BOM) or coordinate an equivalent JSONL with Zenab. Use a separate folder for each model/version. The following column names are the common **recommended handover contract**; Zenab can map existing Hana outputs into this schema.

| Column | Requirement |
|---|---|
| `sample_id`, `conversation_id`, `language` | Copy unchanged from the benchmark. |
| `model`, `model_version`, `strategy` | Identify the frozen model and decoder. |
| `prediction` | Final generated response only; empty string if no response. |
| `status` | `ok` or `error`; add an optional `error_message` for failures. |
| `latency_ms` | Measured generation time per example, or blank if unavailable. |
| `generated_tokens`, `ended_with_eos` | Optional model-specific fields; blank if unavailable. |
| `context`, `input`, `reference` | Optional copies for review; canonical values come from the benchmark. |

The reference is joined **after** generation using `sample_id`; it must never be sent into the generation function. Include decoding parameters and hardware in a separate configuration file. Do not use generated token counts as directly comparable text lengths across different tokenizers.

Before sending results, check that exactly 1,000 unique IDs match the benchmark, the language matches each ID, and all rows including failures are present. If using pandas, read CSV with `keep_default_na=False` so an intentionally empty response remains an empty string. Do not convert a missing prediction to the literal text `nan`.

## 8. Unified evaluation protocol (coordinate with Zenab)

To reproduce Hana's evaluation conventions, use the same text normalization and metric definitions for every model. Compute results separately for Arabic and English on the fixed 500-example subsets. Report any changes in the protocol rather than combining incompatible scores.

| Metric | Shared definition |
|---|---|
| BLEU (0–100) | Corpus BLEU, SacreBLEU 2.6.0; NFC normalize, casefold, extract Unicode regex `\w+` tokens, join by spaces, then `corpus_bleu(preds, [refs], tokenize="none")`. |
| ROUGE-L (0–100) | Mean per-example LCS F1 using the same BLEU word tokens; multiply by 100. Empty token list gives 0. |
| chrF (0–100) | SacreBLEU 2.6.0 `corpus_chrf(preds, [refs])` with default settings, on original decoded texts. |
| Semantic similarity | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, max sequence length 128, normalized 384-dimensional vectors; mean/median cosine of prediction vs reference, clipped to [-1,1]. Empty prediction/reference gives 0. Record the model revision and library version when available. |
| Distinct-1 / Distinct-2 | Unique word n-grams / total word n-grams across predictions within each language, without crossing response boundaries. Word tokens are `re.findall(r"\w+", text.casefold(), flags=re.UNICODE)`; return 0 if no n-grams. |
| Repetition (%) | Percentage of responses containing any repeated word trigram using the same casefolded regex tokens. This is distinct from model-token no-repeat constraints. |
| Language script match (%) | Count alphabetic characters with `ARABIC` or `LATIN` in their Unicode names; label `ar` or `en` if that script is at least 80% of the combined count, otherwise `mixed` (or `unknown` if zero). Compare to expected language. |
| Empty responses (%) | Percentage for which `prediction.strip()` is empty. Report generation errors separately. |
| EOS completion (%) | Percentage reaching the model's EOS, if applicable and recorded. |
| Average response length | Mean casefolded regex word count, not tokenizer-specific token count. |
| Latency | Mean generation time in milliseconds per example; report hardware, batching and timing method, excluding one-time model loading and UI/network time. |
| Loss / Perplexity | Token-weighted target-only cross-entropy excluding padding; PPL = exp(loss). Report separately for each model and language where supported. |

Mean BLEU/chrF across languages is a **macro average**, not a pooled corpus score. Distinct-n depends on sample size and length. Perplexity across different tokenizers is not directly comparable as a model ranking. Script matching is a heuristic, not proof of correct or meaningful language generation. Semantic similarity measures reference resemblance, not direct contextual relevance.

For human evaluation, coordinate a fixed set of sample IDs, randomly blind model identities and independently rate relevance, fluency and coherence on 0–2 and unjustified repetition on 0/1. A score of 0 means poor, 1 partial and 2 good for the first three criteria. Repetition is 1 when present and 0 otherwise. Retain the mapping separately and report number of reviewers/examples and any agreement analysis. Hana's previous blind review used validation examples, not final test examples. Do not tune from human ratings of the final test benchmark.

## 9. What each model owner should deliver

Recommended organization (model-specific paths may differ):

```text
results/<model_name>/<version>/
├── model_config.json
├── training_history.csv
├── training_curves.png
├── validation_results.csv
├── final_test_metrics.csv
├── test_generated_responses.csv
├── final_test_generation_metrics.csv
└── README.md
```

Also provide the final checkpoint, compatible tokenizer, inference code and dependencies for integration. Include tuning records, any training-subset IDs, model/decoder settings, model and tokenizer versions, dataset/benchmark hash verification, representative successful and unsuccessful examples, and known limitations. Clearly identify whether files represent pilot, validation or final held-out results. Do not send massive intermediate caches unless needed.

Hana's Seq2Seq BiLSTM with additive attention has completed training, tuning, validation selection and planned final test evaluation. Its selected decoder is constrained beam search (width 4, no-repeat token trigram, length penalty 0.6). This configuration is model-specific; other owners select their own settings on validation. Standalone LSTM export and integration are still pending at this README cutoff. The shared dataset does not depend on the LSTM package. No completion or receipt is asserted for other models.

## 10. Known limitations and permission scope

- Arabic text is machine-translated, generally closer to MSA than Egyptian Arabic. Awkward phrasing, mistranslations, gender/pronoun errors and disconnected dialogue turns remain. A small AI-assisted audit found 22/100 Arabic and 2/50 English reviewed conversations poor before final filtering; this is not a representative human quality estimate.
- Some reference responses are generic or unrelated. Multiple valid replies may exist for a single context, so low reference-overlap scores can reflect both evaluation limitations and genuine generation failures.
- Semantic leakage screening is candidate-based, not exhaustive. Exact deduplication does not eliminate every paraphrase, translation or partial-context overlap. Pretrained model contamination is not ruled out.
- The dataset is suitable as a working academic comparison baseline, not certified for production chatbots. Do not present preprocessing checks or a successful training run as proof of excellent dialogue quality.
- Academic use, training and internal team sharing permission were reported obtained by Hana from the dataset owners, and the metadata was updated accordingly. Permission evidence is retained separately; public redistribution is **not confirmed**. Keep the dataset and benchmark inside the project team; do not publish them to a public repository, dataset hub or external group without appropriate permissions.

If substantial quality issues require a new dataset or filtered version, agree on a separately versioned dataset and a new evaluation plan for all three models. Do not silently alter v1.0 or change test examples after observing model performance.

## 11. Before starting — team checklist

- [ ] Extract the ZIP and confirm all package files are present.
- [ ] Verify all four JSONL SHA-256 hashes and confirm receipt to Hana.
- [ ] Use the fixed train/validation data; keep test examples reserved.
- [ ] Save configuration, reproducible logs and best checkpoint.
- [ ] Freeze model/decoder before final testing.
- [ ] Generate exactly 1,000 predictions on the shared benchmark and retain IDs/failures.
- [ ] Send the prediction file and evaluation/configuration evidence to Zenab.
- [ ] Provide the model inference interface, assets and dependencies to Basmala.
- [ ] Document limitations, source acknowledgments and AI-assisted work transparently in the final report.

For dataset questions, contact Hana. For cross-model metric consistency and prediction handover, coordinate with Zenab. For application integration, coordinate with Basmala.

**Documentation basis:** Hana's *Technical Progress Documentation — Full Training & Final Evaluation Updated*, Sections 24–28, 36, 43–48, and the recorded benchmark/evaluation outputs. The original dataset repository is linked in Section 2. The file layout and shared evaluation/handback conventions above describe the intended internal release; the actual ZIP, recipient receipt and downstream model runs have not been verified at the time of writing.

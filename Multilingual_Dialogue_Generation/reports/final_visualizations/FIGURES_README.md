# Hana — Final visualizations and architecture diagrams

**Project:** Multilingual Neural Dialogue Generation · Hana's dataset and Seq2Seq workstream  
**Date:** December 8, 2026  
**Scope:** Report-ready figures derived from recorded experimental outputs and frozen data, not fresh model training.

## What to use in the report

Each chart has PNG and SVG versions. PNG is suitable for Word or slides; SVG preserves vector graphics. Each architecture diagram additionally has its editable Graphviz DOT source. The following index gives captions, provenance and interpretation.

| Figure | Report placement / meaning | Source |
|---|---|---|
| 01_split_language_distribution | Dataset statistics: English and Arabic samples per final split | `final_sample_summary.csv`, verified by direct JSONL counts |
| 02_conversation_retention | Data engineering: raw, cleaned, quality-filtered, retained manifest and active conversations; last stage is sample deduplication, not an independent filter | Cumulative technical README, Sections 9–25 and later actual-split audit |
| 03_history_length_distribution | Context construction: prior turn count excluding current input | Direct streaming count of frozen JSONL records |
| 04_quality_flags | Data quality: overlapping heuristic flags in cleaned training records | `quality_summary.csv` |
| 05_semantic_screening | Method comparison on the 120-pair additional query set; AI-assisted labels and limited retrieval coverage | Notebook 02 original cell 50 |
| 06_suffix_adjudication | Follow-up candidate review, not confirmed leakage counts | 417-row master, 13-row adjudication, two source resolutions in master README Section 60 |
| 07_pilot_loss_curves | Pilot training and common development-set loss | Notebook 03 original cell 18 |
| 07_scale_loss_curves | Scale training and development loss, patience 2 | Notebook 03 original cell 26 |
| 07_full_loss_curves | Full training and development loss, patience 2 | Notebook 03 original cell 34 saved epoch logs |
| 08_scale_comparison | Common development-set perplexity across three training runs; training size and epoch budget both vary | Notebook 03 original cell 35 |
| 09_learning_rate | Controlled one-epoch LR continuations, same 100K sample budget | Notebook 03 original cell 44 |
| 10_context_ablation | Matched development examples, with/without context | Notebook 03 original cell 41 |
| 11_full_validation_test | Final tuned checkpoint perplexity overall and by language, complete validation and test | Notebook 03 original cells 46, 58 |
| 12_decoding_repetition | Tuned checkpoint's repeated word-trigram rate, each strategy and language | Notebook 03 original cell 54 |
| 13_decoding_latency | Tuned checkpoint's latency trade-off, each strategy and language | Notebook 03 original cell 54 |
| 14_human_review | Constrained-beam scores, 24 prompts per checkpoint, one blind reviewer; scores are descriptive | Notebook 03 original cell 55 |
| 15_test_generation_lexical | Held-out generation benchmark BLEU, ROUGE-L and chrF by language | Notebook 03 original cell 61 |
| 16_sensitivity_loss_delta | Post-hoc token-loss differences with conservative exclusions; axis is delta multiplied by 100,000 | `SENSITIVITY_METRICS_20261208_173028_232023.csv` |

## Architecture diagrams

| Diagram | Content |
|---|---|
| `01_dataset_pipeline` | Exact normalization and quality filtering, multilingual screening, group-aware splitting, extraction, deduplication, dataset freeze and post-freeze audit. |
| `02_seq2seq_architecture` | Shared 8K BPE and embedding, bidirectional LSTM, hidden/cell bridges, decoder, masked additive attention, vocabulary projection, training loss and frozen decoding. Based on original notebook 03 and frozen inference implementation. |
| `03_inference_integration` | Local common adapter, isolated import, frozen assets and output contract. The team application is explicitly marked pending, not demonstrated integration. |

## Key results and interpretation

- Frozen dataset: 691,885 samples (train 548,748; validation 67,710; test 75,427).
- Common 2,000-example development perplexity: pilot 125.2253, scale 56.4349, full 36.1534. Pilot ran three epochs; scale and full had early-stopping patience 2 and completed six epochs without triggering it. The two later learning-rate continuations used one epoch on 100,000 samples each. Selected LR 0.0003.
- Context ablation: 3.6080 with history versus 3.6964 without history on 1,714 matched development examples. This is not a final test result.
- Complete validation PPL 34.9768, complete held-out test PPL 35.3996. Test English PPL 30.8576; Arabic PPL 41.2418. Cross-model PPL comparisons require compatible tokenization/objective, and these are only Hana's results.
- Frozen decoder: beam 4, no-repeat token trigram, length penalty 0.6. Tuned constrained beam produced zero repeated word trigrams in the 200-prompt validation generation evaluation. Final shared test generation (500 prompts per language) produced 0% empty responses, 100% script match, 99.9% EOS completion, 0.7% repeated word trigrams, mean semantic cosine about 0.2702. Mean latency was approximately 51.8 ms in the recorded benchmark environment. This does not guarantee relevance or response quality. Script match is not a semantic language identification metric. Full metric tables are included in `source_data/test_generation.csv` and `source_data/validation_generation.csv`.
- Blind human review: 144 validation responses across two checkpoints and three decoders. One reviewer, 0–2 relevance/fluency/coherence scale. The tuned beam does not improve every human metric; contextual relevance remains limited.
- Follow-up suffix audit final AI-assisted counts: 282 similar topic, 131 unrelated, two partial Q&A overlaps, one template variant, one partial response overlap; no confirmed complete conversation duplicate among reviewed candidates. Independent human verification pending. The later audit is targeted and does not prove absence of leakage.
- Sensitivity: validation excluded 12 samples and test excluded six, only from metric aggregation; original dataset and weights unchanged. Token-loss changes: −0.00004905454 validation and −0.00000183550 test. Original metrics remain primary. This is post-hoc, not a new blind test.

## Regeneration

Extract `reports/final_visualizations/` inside the inner project directory. The saved aggregate CSVs in `source_data/` are sufficient to regenerate the charts without running the model or loading the original datasets. The notebook table snapshots are rounded at the displayed precision (normally four decimals); the sensitivity CSV is retained at source precision. The original project CSVs remain authoritative for higher-precision analyses. The conversation-stage table derives from recorded audit counts, and the suffix category counts were cross-checked by combining the actual 417-row review with the 13-case adjudication and the two documented source resolutions. No held-out dialogue text is included in this add-on.

Install or use a compatible Python environment containing pandas, numpy and matplotlib. Optional Graphviz `dot` on PATH regenerates the diagrams. From the inner project root:

```powershell
python -B reports/final_visualizations/generate_figures.py
```

This regenerates figures only. It does not write into the original training, dataset or model directories. It does not modify the frozen weights or JSONLs. Do not rerun historical training notebooks merely to create figures.

### Direct checks during this figure preparation

The three uploaded JSONL files were read in full to count split/language/history length and recompute SHA-256. Counts and hashes match the freeze record:

| Split | Count | SHA-256 |
|---|---:|---|
| train | 548748 | `1c4962dd44f288fea9c0fad81ed81eb9f732e7b69a3b21d469ac1613b269ade7` |
| validation | 67710 | `20fb3a3803f7ffde51c6666ca7d88cc2a2c1ace2795328cb1c97490b5b0601fb` |
| test | 75427 | `2f109e8b29174c138241497c4ed0f0fc87df2ff4e1d86ff29dc32f2cd34562f2` |

Saved notebook outputs, original aggregate CSVs and review files were used as evidence, not independently rerun training or GPU evaluation. This figure creation is AI-assisted and requires Hana's review. The actual large local project archive is not available for verification in this preparation; adding the folder and checking the final archive remain local steps.

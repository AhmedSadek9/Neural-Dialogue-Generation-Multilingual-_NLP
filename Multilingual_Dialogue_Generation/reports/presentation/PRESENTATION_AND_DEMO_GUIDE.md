# Hana — Presentation, live demonstration and discussion guide

**Project:** Multilingual Neural Dialogue Generation (Option 2)  
**Scope:** Hana's shared data and Seq2Seq contribution; editable slides for team assembly.  
**Date:** December 8, 2026

## Files and placement

Copy this `presentation/` folder inside the existing inner project's `reports/` folder. Keep the previous `final_visualizations/`, academic report and audit evidence. The presentation is not a replacement for the complete team deck. Seven slides include English speaker notes. The suggested speaking allocation of 3–4 minutes is a flexible planning assumption, not a course-imposed duration. Coordinate with the team.

| File | Purpose |
|---|---|
| `Hana_Presentation_Contribution.pptx` | Seven editable slides with speaker notes; shared dataset, leakage, Seq2Seq and evaluation |
| `demo_seq2seq.py` | Real CPU inference through the existing isolated adapter; four bilingual examples and optional interactive mode |
| `PRESENTATION_AND_DEMO_GUIDE.md` | Rehearsal, troubleshooting, discussion questions and known limitations |

## Live demonstration — Windows / PowerShell

Use the extracted inner project, not the compressed archive. Select the compatible Python environment (the previously tested local configuration was Python 3.11.3, PyTorch 2.11.0+cu128 and tokenizers 0.23.3). The required model directory is `models/Seq2Seq_LSTM_v1.0/`, with the original six frozen assets and the later isolated `adapter.py`. Do not replace the adapter with the older standalone ZIP, which predates it. Do not rerun training, notebook export or dataset freeze.

```powershell
$env:PYTHONUTF8 = "1"
python -B reports/presentation/demo_seq2seq.py
```

For new prompts:

```powershell
python -B reports/presentation/demo_seq2seq.py --interactive
```

The script sets `SEQ2SEQ_DEVICE=cpu` before import, loads the adapter once, and prints the actual response dictionary for every example. Generation time is measured by the existing adapter and excludes initial loading. If Arabic is displayed incorrectly, use VS Code's UTF-8 terminal and a font that supports Arabic; display issues are not automatically model errors. The two context examples use newly authored history strings, so do not expect exact parity with the historical context examples.

### Rehearsal checklist

1. Run the script locally before the discussion; confirm all four calls return a dictionary with `response`, `model_name`, `generation_time_seconds`, `token_count`, `ended_with_eos`.
2. Demonstrate an English input, Arabic input and optionally an input with two preceding turns. Explain that outputs are generated, not fetched from a prewritten answer list.
3. Do not promise a fluent or specific answer to every prompt. The model has documented relevance and coherence limitations. If an answer is weak, explain the failure rather than changing test metrics or silently retrying until a good answer appears.
4. If the live environment fails, present the historical adapter smoke-test output as **recorded evidence**, not live generation. A missing `tokenizers`/`torch` import requires the recorded dependencies in the selected environment; a missing adapter means the extracted project is incomplete. Do not bypass the frozen asset hash checks.
5. CPU is the locally tested generation default. Local CUDA loss evaluation succeeded, but Arabic autoregressive GPU generation was previously unstable. The actual three-model application integration is a separate pending task.

Historical smoke tests (from technical README §64): English weekend prompt → `I don't know what to do.`; Arabic weekend prompt → `أحب الذهاب إلى السينما، وأنت؟`. Both completed with EOS. These are historical observations, not guaranteed new outputs. Initial adapter testing passed 10/10 cases; after import isolation, two no-context parity checks passed. The actual local CPU demo subsequently passed nine calls (eight predefined plus one interactive); all terminated with EOS.

## Discussion questions and answers

**1. What did you personally implement?** I own the shared dataset preparation and Seq2Seq LSTM workstreams: data selection, exploration, cleaning, leakage mitigation, final splits, tokenizer, recurrent architecture, training, optimization, evaluation and the frozen adapter. Other team members own their respective models and application/RAG integration.

**2. Why not Alexandria EG?** It had good structural quality, but only 4,252 potential bilingual training pairs and two-to-four-turn conversations. Anees had 817,707 potential original training pairs and longer dialogues. The trade-off is imperfect machine-translated Arabic. Dataset owner permission was reported for academic use/training/internal sharing; public redistribution is not confirmed. Instructor eligibility is a separate question.

**3. What was the cross-language leakage risk?** English and Arabic files were not reliably aligned by position. A translated conversation could therefore occur in another split even with distinct IDs. Exact same-language deduplication alone would miss it. I used multilingual embedding retrieval, ordered turn-level matching, train quarantine and group-aware splitting, followed by exact sample fingerprint checks.

**4. How does ordered matching work?** For normalized turn vectors, the clipped dot-product similarity is used in a dynamic-programming recurrence that maximizes an order-preserving sequence of matched turn scores. The final sum is divided by the longer conversation length. A score of at least 0.50 flags a candidate; it does not prove semantic equivalence. The exploratory calibration labels were AI-assisted, not an independently blinded gold standard.

**5. What did the later leakage audit discover?** The suffix-based search uncovered an original candidate-coverage gap: 417 newly retrieved cross-language train–evaluation pairs above the screening threshold. All were AI-reviewed; no full conversation duplicate was confirmed among them. Partial Q&A, response and template overlap were retained as limitations. A targeted 40-case supplied human review is complete; four full-equivalence labels remain disputed.

**6. Why did you not retrain after finding that gap?** The initial check excluded 12 validation and six test samples. The extended check excluded 18 validation and 12 test samples, without changing the dataset. Loss changed by −0.00002678 and +0.00003218 respectively (both relative changes below 0.001%). This supports retaining the original dataset and primary metrics for this model, not proving zero leakage, not a new blind test, and not evidence for other models. If a material leak is later verified, agree on versioned remediation with the team.

**7. Why a shared BPE tokenizer?** A bilingual byte-level vocabulary of 8,000 tokens handles English and Arabic with a common representation, reducing vocabulary size and providing subword coverage. It was trained on the pilot training subset, not held-out data. Special tokens represent padding, unknown, start/end, language and turn separation. Source length is at most 96; target length 48 including special tokens.

**8. Why a bidirectional encoder?** It can combine both directions of the observed source sequence, helping represent context. Each direction has hidden size 128; concatenated hidden and cell states are mapped to the 256-dimensional unidirectional decoder. The decoder remains autoregressive at inference, so it does not access future target tokens.

**9. What is additive attention?** Learned projections of encoder output and decoder state are combined through tanh, scored, masked over padding and normalized with softmax. The weighted sum of encoder outputs is concatenated with the decoder state/output for the vocabulary projection. This implementation does not feed the previous attention context back into the LSTM input.

**10. What is teacher forcing?** At training, shifted ground-truth target tokens are fed to the decoder to predict the next token, with padding ignored by the loss. At inference, the decoder instead receives generated tokens. This difference may cause exposure bias.

**11. Did you use early stopping?** Yes, in the scale and full runs, patience 2 on development loss. Both completed six epochs because the condition did not trigger. The pilot was fixed at three epochs. Best checkpoints were saved. I used Adam, dropout 0.2 and gradient clipping 1.0. The lower learning rate 0.0003 won the controlled continuation comparison against 0.001.

**12. What does the context ablation show?** On 1,714 development examples, teacher-forced loss was 3.6080 with context and 3.6964 without, a decrease of 0.0884. It supports the value of context on that subset, not guaranteed improved responses on each individual prompt.

**13. Why constrained beam search?** Beam width 4 searches multiple high-score sequences. A no-repeat token trigram rule reduces exact token sequence repetition, and length penalty 0.6 reduces short-output preference. It does not eliminate all repeated words, guarantee relevance, or generate factually grounded answers. Selection was made on validation before the test.

**14. What is perplexity?** It is the exponential of average token cross-entropy. The frozen model's held-out loss 3.5667 corresponds to PPL 35.3996. Do not directly rank perplexities across different tokenizers or incompatible training objectives. Compare the three models' generation on the common benchmark and common metrics.

**15. Why are BLEU and ROUGE low?** Open-domain dialogue admits many valid answers; reference overlap is not equivalent to conversational quality. Nevertheless, the low lexical and cosine scores and limited human relevance/coherence show genuine weaknesses. Report them alongside script match, EOS, repetition, diversity, speed and qualitative examples. Human validation was one reviewer over 144 responses, not a large multi-rater test.

**16. Is the model ready to integrate?** Its frozen CPU inference and common adapter were locally tested, including protection against generic `inference` module name collision. Full application integration and teammate receipt have not yet been confirmed. Frozen decoding options cannot be arbitrarily overridden by the adapter.

**17. What are the major limitations?** Machine-translated Arabic, limited context window, generic replies, targeted rather than exhaustive semantic screening, limited targeted human review with unresolved disagreement, low reference similarity, and historical Colab notebooks not independently replayed end-to-end. This is a traditional baseline, not a general-purpose trustworthy assistant.

**18. What AI assistance was used?** Planning, coding/debugging guidance, AI-assisted dataset review labels, visualization and writing support. These need explicit disclosure, and Hana should review and understand the actual code and reported results. The AI-assisted leakage annotations are distinct from the completed blind human generation review.

## Evidence and verification scope

Source material: cumulative technical README dated December 8 (Sections 5–25, 29–46, 53–67), original notebook histories, frozen inference source, the Step 3 figure source tables, sensitivity JSON and Hana's academic contribution report. The deck was rendered for layout inspection. Demo code was compiled and exercised against a synthetic adapter fixture for interface flow only; the real local adapter and its dependency environment were not available for execution during this packaging step. That packaging-stage test was synthetic. Subsequent actual CPU execution and extended CUDA sensitivity evaluation are recorded in master README §§70–73. Preserve original results; the local JSON and CSV outputs must be checked in the final archive.


## Final update — December 8

Targeted human review: 40/40 cases; 70% raw later agreement (kappa 0.5195), 75% harmonized agreement (kappa 0.5859). Four full-equivalence judgments are disputed. The review is not exhaustive and its blind conditions are not independently verified. Extended sensitivity exclusions: 18 validation, 12 test; unchanged primary metrics. Actual interactive response: `i am a teacher , i'm a teacher.` (130.59 ms, 10 tokens, EOS true). Explain semantic repetition as a limitation.

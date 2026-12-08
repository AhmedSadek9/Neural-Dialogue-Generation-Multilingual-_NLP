# Targeted human review analysis — Hana

Private analysis only. Do not send joined labels or sample evidence to the blind reviewer before any follow-up.

40/40 completed, 39 high and 1 medium confidence. Exact initial agreement 22/40 (kappa 0.370629); exact later agreement 28/40 (kappa 0.519520). Harmonizing only two qualified AI labels into their base categories gives 30/40 (kappa 0.585921). Raw labels are retained. These are agreement measures, not accuracy against gold labels.

Four human full-equivalence flags remain disputed. All eight conversations are retained, yielding 24 samples (12 train, 6 validation, 6 test). The additional 12 evaluation samples do not overlap the previous 18 exclusions or the fixed 1,000-example generation benchmark. All three dataset hashes and benchmark hash matched. The analysis is targeted and post-hoc, not a new blind test; no retraining or dataset changes were performed.

The combined sensitivity plan retains all previous exclusions and adds the four disputed evaluation conversations: validation 18, test 12. Expected filtered counts: 67,692 validation; 75,415 test. No new loss values until execution.

## Files
- HUMAN_REVIEW_40_COMPLETED.csv: returned labels, preserved as structured data.
- HUMAN_AI_JOINED_40.csv: private mapping, human labels, AI labels, comparisons.
- *_confusion.csv: observed label-pair counts.
- HUMAN_REVIEW_SUMMARY.json: results, provenance and limits.
- FOUR_FLAGGED_PAIRS_SAMPLE_EVIDENCE.md: actual 24 retained sample records and provisional observations.
- HUMAN_REVIEW_SENSITIVITY_PLAN.json: additive exclusion plan, no frozen artifact overwritten.
- run_human_review_sensitivity_cuda.py: adaptation of previous successful CUDA evaluation; syntax checked only, not executed here.

## Run
Place these files in the sibling audit directory `ANEES_TRAIN_EVAL_AUDIT/independent_human_review/analysis/`. From the inner project root with the existing CUDA venv active, execute:

```powershell
$env:PYTHONUTF8 = "1"
python -B ..\ANEES_TRAIN_EVAL_AUDIT\independent_human_review\analysis\run_human_review_sensitivity_cuda.py
```

This evaluates the frozen model over the original validation and test files using FP32 on CUDA and computes both original and filtered loss/PPL. It writes timestamped new reports in analysis. No training or rewriting of frozen files. Do not use results for test-set tuning.

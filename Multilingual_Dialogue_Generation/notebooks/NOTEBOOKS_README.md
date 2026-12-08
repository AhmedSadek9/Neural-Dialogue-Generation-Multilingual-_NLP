# Hana — Notebook reading and reproducibility guide

**Project:** Multilingual Neural Dialogue Generation | Shared dataset and Seq2Seq workstream  
**Date:** 2026-12-08

## Notebook index

| File | Purpose |
|---|---|
| `01_dataset_exploration.ipynb` | Alexandria EG candidate exploration, quality and pair-count analysis |
| `02_anees_exploration.ipynb` | Anees cleaning, quality audit, semantic screening, grouping, splitting, extraction and freeze |
| `03_seq2seq_lstm_attention.ipynb` | Seq2Seq pilot/scale/full training, validation experiments, final test and export |
| `export_seq2seq.py` | Original standalone export and saved-prediction regression verification |

All original notebook cells, code, outputs, metadata and saved errors are retained. New Markdown headings refer to original physical cell numbers. The export script is unchanged. The documentation is AI-assisted and must be reviewed by Hana. No experimental cell was executed during this editing pass.

## Recommended local use (Windows)

Extract the delivery archive, open the inner project directory (the one containing `data`, `models`, `notebooks`, and `experiments`) in VS Code, and use Python 3.11.3 with the project's recorded dependencies. The original `requirements.txt` files are retained; check the appropriate PyTorch installation for your CPU/CUDA environment. The virtual environment is not distributed. Select the newly created environment as the notebook kernel.

For demonstration, use the existing frozen model and adapter; no training notebook needs to run. From the inner project directory, with compatible PyTorch and tokenizers installed:

```powershell
$env:SEQ2SEQ_DEVICE = "cpu"
@'
from pathlib import Path
import importlib.util
p = Path("models/Seq2Seq_LSTM_v1.0/adapter.py").resolve()
spec = importlib.util.spec_from_file_location("hana_seq2seq_adapter", p)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)
print(adapter.generate_response("What do you like to read?", "en", context=[]))
'@ | python -B -
```

CPU is the locally tested generation default; CUDA was successfully used for full loss evaluation, but local CUDA autoregressive generation has previously shown instability. The adapter uses frozen decoding settings; arbitrary decoding options are not accepted.

## Historical experiment replay (Colab)

- Notebooks 02 and 03 were executed in Colab with persistent Drive artifacts and multiple runtime recovery points. They are not drop-in Windows Run All notebooks.
- Use a **separate working copy** of the entire project for any replay. Adjust all historical `/content/drive/MyDrive/Multilingual_Dialogue_Generation` references to that scratch copy; never point writing cells to the frozen delivery project. Restore the matching raw data, reviewed CSVs, manifests, embeddings and checkpoint dependencies. Original notebook 02 also uses `/content/anees/dataset` from the clone.
- Notebook 02 original cell 62 expects an upload named `qualitative_review_ai_assisted.csv` (saved under `experiments/dataset_quality_audit/`). Use the recorded review, not invented labels. Original cell 68 has a retained NameError because `filtered_conversations` was unavailable at that execution. Re-run original cells 65–67 after restoring prerequisites, or resume at 69 using the recorded filtering CSVs and restored cleaned conversation lists. This recovery procedure was derived from the code; it was not executed here.
- Notebook 02 cells 102/104 write the dataset/metadata. Notebook 03 cell 21 updates permission metadata, 17/25/34/43 train or resume, 51 produces the blind review and mapping, and 56 freezes a model. Do not replay these on the delivered artifacts. Preserve the completed human review, and do not use test data for tuning.
- Notebook 03 original cell 64 uses `export_seq2seq.py` with the original tokenizer version 0.23.3. The script verifies the frozen hashes and 12 saved predictions and can overwrite standalone export artifacts and the parity CSV. It does not export the later adapter; retain the tested model folder separately.
- Scale and full training have early-stopping patience 2 in original cells 24/25 and 33/34 respectively. Saved histories show all six epochs completed. The pilot is a fixed three-epoch run.

Optional export replay command **only in a scratch copy**, from its inner project directory, in a compatible environment:

```powershell
python -B notebooks/export_seq2seq.py --final-model-dir experiments/seq2seq/final_model_v1 --device cpu
```

Exact prediction parity is an empirical test, not a guarantee across environments. The current standalone package is already exported; no export replay is necessary for handover.

## Evidence and limitations

- The historical experiment results and saved plots are evidence of prior runs, not fresh independent reruns.
- The original candidate screening and later leakage audits are targeted, not exhaustive. The later sensitivity results are post-hoc and do not establish a new blind test. Independent human leakage verification remains pending.
- Use the cumulative technical documentation and separate audit reports for the latest findings, not historical metadata alone.
- Academic use, model training and internal team sharing permission were reported by Hana; public redistribution is not confirmed. Keep held-out references and private human-review mapping restricted to their intended evaluation roles.
- Course requirements call for disclosure of AI-assisted work. Hana should review and be able to explain the code, analysis and added documentation.

## Editing verification

| Notebook | Original cells preserved | Added Markdown cells | Original output objects retained | Historical error outputs |
|---|---:|---:|---:|---:|
| 01 | 11 | 7 | 26 | 0 |
| 02 | 105 | 30 | 186 | 1 |
| 03 | 73 | 27 | 177 | 0 |

All three notebooks passed notebook format validation and parsed original-cell equality checks. No original code cell or output object was removed or changed. Notebook JSON serialization differs due to the inserted Markdown; original cell contents and metadata are identical. The export script passed Python compilation and byte equality. Full replay and runtime validation were not performed in this editing pass.

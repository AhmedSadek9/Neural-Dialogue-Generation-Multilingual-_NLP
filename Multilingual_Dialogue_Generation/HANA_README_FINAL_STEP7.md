# Multilingual Neural Dialogue Generation
## Hana — Technical Progress Documentation

**LATEST HANDOVER STATUS — December 8, 2026 (Step 8, pre-archive verification):** Hana's individual dataset and Seq2Seq deliverables are prepared and locally verified within the recorded scope. The updated academic report, seven-slide presentation and demonstration guide incorporate the Step 7 human-review and extended sensitivity results. The local requirements were refreshed, `pip check` reported no broken requirements, and the recorded pre-ZIP check passed all 605 required-file checks. The subsequent inventory listed 612 files outside the excluded directories. The old archive and `old/` folder were reported deleted; a new complete internal archive must still be created and checked, and recipient acceptance is pending. See **Section 74** for the current handover checklist and team-specific entry points. No dataset, model weights, experiment results or earlier documentation have been removed or changed in this README revision.

**Reading guide:** Section 74 and this latest status take precedence over earlier progress statements, including the older pending report/export/requirements/archive instructions below. Sections 1–73 are retained verbatim as the historical technical record. Start with `FINAL_HANDOVER_INSTRUCTIONS.txt` for extraction and verification; use Section 64 for integration and Section 46 for the common benchmark.

**Current status — December 8, 2026 (Step 7 completed within targeted scope):** Supplied 40-case blinded-review results analyzed, four human-flagged full-equivalence disagreements retained, and extended local CUDA sensitivity completed after conservative exclusion of 30 evaluation samples. Baseline reproduction passed; validation and test token-loss changes are both below 0.001% in relative magnitude. Retain frozen Anees v1.0 and Seq2Seq v1.0 without dataset/model changes or retraining. One custom interactive CPU generation and clean exit also completed (9/9 demonstrated calls). See Sections 71–73. Reviewer independence is not independently authenticated; results are not an exhaustive leakage guarantee. Report/slide updates, final archive checks, team comparison/integration and handover remain pending. All earlier status records are historical.

**Current status — December 8, 2026 (Step 6, report and demonstration update):** Final report-ready visualizations and architecture diagrams have been prepared, Hana's academic report contribution and editable presentation have been prepared, and the four predefined CPU live-demo cases completed successfully in two local runs (8/8 calls, identical responses and EOS completion in both runs). Interactive mode opened successfully; a completed custom response has not yet been supplied. See Sections 68–70 for the new deliverables, local demo evidence, file purposes, and current checklist. The frozen dataset/model and all earlier documentation are unchanged. Independent human leakage verification, instructor eligibility confirmation where needed, final team comparison/integration and archive verification/handover remain outstanding. All previous progress statements are historical.

**Current status — December 8, 2026 (Hana finalization update):** Technical dataset/leakage audit, frozen Seq2Seq evaluation, local common adapter and import-isolation tests, and notebook documentation are complete within their recorded scope. Early stopping was implemented in scale/full training (patience 2; six epochs completed). The complete project ZIP was created and pruned as reported; updated-file insertion and final archive verification, figures, report, slides, live demo, independent human leakage review and team integration remain pending. See Sections 63–67 for the latest progress, merged notebook guide and complete file-purpose register. All earlier status statements are historical.

**Current status — December 8, 2026 (final technical audit update):** All 417 suffix candidates reviewed; 13 cases inspected at retained-sample level; both unclear translations resolved by content-based source review. Local CUDA sensitivity evaluation and Colab baseline reproduction passed. Retain frozen Anees v1.0 and Seq2Seq v1.0; no retraining or dataset edits. Independent human verification and application integration remain pending. See Sections 58–62. Earlier update notes below are historical.

**Latest update — December 8, 2026:** Standalone export and local CPU tests completed; Anees v1.0 remains frozen while additional leakage screening is in progress (360/417 suffix candidates reviewed, 12 uncertain, no confirmed full-conversation leak in reviewed candidates). See Sections 53–57 for current results, new artifacts and remaining work. The December 7 record below is preserved as historical evidence.

**Project:** NLP Final Project — Option 2: Multilingual Neural Dialogue Generation  
**Team Member:** Hana  
**Responsibilities:** Shared Dataset Pipeline & Seq2Seq LSTM/GRU Model  
**Last Updated:** December 7, 2026 — full training, final evaluation, dataset handover and export-status update  
**Current Phase:** Dataset v1.0 ready for internal handover; final Seq2Seq model frozen and evaluated; standalone export repair and integration pending  
**Development Environment:** VS Code, Jupyter Notebook, Python, PyTorch, CUDA  
**Cloud Environment:** Google Colab (Tesla T4) and persistent Google Drive storage  
**Approval status:** Technical verification passed; academic use, model training and internal team sharing permitted as reported by Hana; public redistribution not confirmed

---

## Executive status — December 7, 2026

- Local environment configured and CUDA verified; Colab migration and GPU recovery completed.
- Alexandria EG investigated; Anees selected as the larger bilingual multi-turn technical candidate.
- 123,796 raw conversation records → 121,682 initially cleaned → 120,956 quality-filtered → 109,622 retained after semantic-risk quarantine.
- 237 embedding shards, 1,062,066 turn vectors, 928,854 candidate pairs scored, and 47 scoring chunks saved.
- 691,885 unique normalized context–response samples exported: 548,748 train, 67,710 validation, 75,427 test. Final implemented split/sample integrity checks passed and v1.0 frozen with SHA-256 hashes on December 6, 2026.
- Academic use, model training and internal team sharing permission reported obtained from dataset owners; metadata updated and all three frozen JSONL hashes reverified. Public redistribution is not confirmed. Actual team receipt remains unconfirmed.
- Colab account transition completed; shared Drive access, GPU computation and write permission verified on Tesla T4. One bilingual 8,000-token byte-level BPE tokenizer and a 5,984,960-parameter bidirectional LSTM encoder / LSTM decoder with additive attention were implemented and technically verified.
- Pilot (20K, 3 epochs), scale (100K, 6 epochs), and full (548,748, 6 epochs) experiments completed. On the common 2,000-example development set, loss improved from 4.8301 (pilot) to 4.0331 (scale) and 3.5878 (full); PPL improved from 125.2253 to 56.4349 and 36.1534. Full training took 3,252.2688 s.
- Three decoding strategies compared; context ablation on 1,714 examples showed a 0.0884 reduction in token loss with history. Controlled LR continuation on 100K training examples favored 0.0003 over 0.001; development loss reached 3.5606.
- Full validation (67,710 examples): tuned loss 3.5547, PPL 34.9768. Expanded generation compared 1,200 responses from two checkpoints and three decoders; lexical, semantic, script, diversity, repetition and timing metrics computed. Blind review completed on 144 validation responses. Human relevance/coherence remain limited; selected tuned constrained beam after balancing human and automatic evidence.
- Final model v1.0 frozen before test evaluation: `tuned_lr_0.0003`, constrained beam width 4, no-repeat token trigram, length penalty 0.6; frozen weights hash reported and tensor verification passed.
- Complete held-out test evaluation (75,427 examples): token loss 3.5667, PPL 35.3996. Balanced shared test generation benchmark (1,000 examples; 500 per language): 0% empty responses, 100% script match, 0.7% repeated word trigrams, 99.9% EOS completion, mean cosine 0.2702. Low lexical scores and contextual limitations remain.
- Shared dataset remains the working academic baseline after quality reassessment. Team handover package now includes the six dataset files, existing README, and fixed generation benchmark. A private Telegram ZIP transfer was proposed; actual creation, sending and receipt are not verified.
- Standalone export Cell 62 failed at source extraction (`OSError: source code not available`). AST/history repair was proposed but not yet executed. No successful standalone export, parity test, local deployment or application integration is claimed.

**Evidence convention:** Sections 1–36 preserve the historical dataset pipeline, environment, pilot and permission milestones, with stale current-status statements revised. Earlier dataset and pilot documentation was retained, with original evidence references. Sections 37–40 use the inspected `03_seq2seq_lstm_attention (2)(1).ipynb` (41 populated/executed cells, four empty cells; physical cell numbers are not execution counts). Sections 41–42 use the supplied tuning and expanded validation logs (`Pasted text(20261207-004955).txt`, `Pasted text(20261207-005844).txt`). Sections 43–46 use the user-reported cell 49–61 outputs and the directly inspected completed blind-review CSV; private mapping and actual cloud weights/JSONL artifacts are not independently available for re-verification here. Section 47 reflects the latest dataset decision and planned team transfer; Section 48 documents the observed export traceback and unexecuted repair. Saved outputs establish reported experimental runs, not independent reruns. Derived percentages and aggregate means are calculated from recorded counts and metrics; planned operations are explicitly separated from completed work. This version is a cumulative progress record, not a claim of fully deployed software.

---

# 1. Project Overview

The objective of this project is to develop a multilingual neural dialogue generation system capable of generating meaningful, coherent, and contextually relevant conversational responses.

The system is intended to support two languages:

- English.
- Arabic.

The generated response should be in the same language as the user's input. The system is not designed as a machine translation system, a rule-based chatbot, or a predefined response retrieval system.

Instead, the models will learn conversational patterns from dialogue datasets and generate responses autoregressively.

The project compares three different neural architectures using a shared dataset and consistent evaluation conditions.

| Model | Architecture | Owner |
|---|---|---|
| Model 1 | Seq2Seq LSTM/GRU with Attention | Hana |
| Model 2 | Transformer Implemented from Scratch | Sadek |
| Model 3 | Fine-tuned Pretrained Transformer | Toqa |

Additional project responsibilities include generation optimization, model evaluation, application integration, and an optional documentation-based RAG system.

---

# 2. Hana's Responsibilities

Hana is responsible for two major project workstreams.

## 2.1 Shared Dataset Pipeline

The dataset pipeline is a project-wide dependency because all three models require consistent conversational training data.

Responsibilities include:

- Researching and comparing candidate conversational datasets.
- Verifying multilingual support.
- Downloading and inspecting raw datasets.
- Performing exploratory data analysis.
- Analyzing conversation lengths and language distributions.
- Detecting invalid, missing, and duplicated records.
- Investigating translation quality.
- Cleaning and preprocessing conversational text.
- Detecting within-language and cross-language data leakage.
- Creating reproducible training, validation, and testing splits.
- Extracting context–response pairs.
- Exporting a standardized dataset for all model owners.
- Documenting dataset characteristics, limitations, and licensing conditions.

## 2.2 Seq2Seq Model Development

The second workstream includes (implementation, training, optimization, model selection and planned final evaluation complete; standalone inference export and application integration outstanding):

- Tokenization and vocabulary construction.
- Special token handling.
- PyTorch Dataset and DataLoader implementation.
- LSTM-based encoder.
- LSTM-based decoder.
- Attention mechanism.
- Teacher forcing.
- Training and validation loops.
- Hyperparameter optimization.
- Model checkpointing.
- Autoregressive inference.
- Evaluation and error analysis.
- Integration with the interactive application.

The Seq2Seq architecture has completed pilot, scale, full training, controlled LR continuation, validation selection and held-out evaluation. The frozen dataset has passed re-verification and reported permissions have been recorded. See Sections 29–48 for results, final benchmark and remaining deployment tasks.

---

# 3. Phase 0 — Environment Setup

**Status: Completed**

The local development environment was successfully configured and verified before starting dataset-related tasks.

## 3.1 Hardware Configuration

| Component | Specification |
|---|---|
| Operating System | Windows |
| GPU | NVIDIA GeForce RTX 2050 |
| Dedicated GPU Memory | 4 GB |
| NVIDIA Driver | 610.78 |
| CUDA Version Reported by NVIDIA-SMI | 13.3 |
| PyTorch CUDA Runtime | 12.8 |
| Development IDE | Visual Studio Code |

The NVIDIA GPU was successfully detected using the `nvidia-smi` command.

The GPU is suitable for developing and testing neural models and running moderately sized experiments. However, its 4 GB VRAM limits the practical batch size and model complexity during full-scale training.

## 3.2 Python Environment Configuration

The initial virtual environment was created using Python 3.9.0.

After inspecting the available Python installations, Python 3.11.3 was selected to improve compatibility with the required deep learning and NLP libraries.

The old virtual environment was removed and recreated using Python 3.11:

`py -3.11 -m venv venv`

The new environment was successfully activated, and the package manager was upgraded.

Final configuration:

| Component | Version |
|---|---|
| Python | 3.11.3 |
| Pip | 26.3 |
| Virtual Environment | venv |

## 3.3 Project Directory Structure

A structured repository was created through the VS Code PowerShell terminal.

- Multilingual_Dialogue_Generation/
  - data/
    - raw/
    - processed/
    - scripts/
  - notebooks/
    - 01_dataset_exploration.ipynb
    - 02_anees_exploration.ipynb
  - models/
    - seq2seq/
  - checkpoints/
  - experiments/
  - reports/
  - downloads/
  - venv/
  - requirements.txt
  - README.md
  - .gitignore

Raw datasets are separated from processed datasets to preserve the original data and improve reproducibility.

Notebooks are used for exploratory analysis and experiments, while model implementation and reusable processing scripts will be organized separately.

## 3.4 Installed Libraries

The following major libraries were successfully installed:

| Library | Version |
|---|---|
| PyTorch | 2.11.0+cu128 |
| Pandas | 3.1.2 |
| NumPy | 2.4.6 |
| Hugging Face Datasets | 5.2.0 |
| Hugging Face Hub | 2.6.0 |
| Matplotlib | 3.11.2 |
| Seaborn | 0.13.2 |
| PyArrow | 26.0.1 |
| Jupyter | 1.1.1 |
| IPyKernel | 7.4.0 |
| Sentence Transformers | 6.3.0 |
| Transformers | 5.26.0 |
| Scikit-learn | 1.9.1 |
| SciPy | 1.17.1 |

The initial environment dependencies were exported to `requirements.txt`.

The local PyTorch wheel reference was replaced with the corresponding version identifier to avoid storing a machine-specific installation path.

The requirements file should be refreshed after the additional semantic similarity libraries are installed, and the PyTorch CUDA package index should be documented in the installation instructions.

## 3.5 PyTorch Installation Challenges

The CUDA-enabled PyTorch package was initially installed using pip.

However, the package download repeatedly failed after downloading approximately 1.5 GB of the required 2.75 GB package.

The following solutions were attempted:

1. Increasing the network timeout.
2. Increasing retry limits.
3. Increasing download resume attempts.

The second installation attempt also failed after 21 download attempts.

To resolve this issue, the PyTorch wheel was downloaded directly using `curl`, allowing the file to be downloaded separately from the installation process.

The complete wheel was downloaded successfully.

The downloaded file was verified using SHA256:

`90ef0c2454e5296a9fb021ddd42252e4ce1abe2c0a4988a173ef90a6cded0bf5`

The calculated hash matched the expected hash.

PyTorch was then successfully installed from the verified local wheel.

## 3.6 CUDA Verification

CUDA functionality was tested by creating a tensor directly on the NVIDIA GPU.

Results:

| Test | Result |
|---|---|
| PyTorch Import | PASS |
| PyTorch Version | 2.11.0+cu128 |
| CUDA Available | True |
| CUDA Runtime | 12.8 |
| GPU Detection | NVIDIA GeForce RTX 2050 |
| GPU Tensor Creation | PASS |
| Dependency Check | No broken requirements found |

The Jupyter Notebook kernel was also verified to use the correct Python 3.11 virtual environment.

The notebook successfully detected CUDA and selected the GPU as its computation device.

This confirmed that the local environment was operational.

---

# 4. Phase 1 — Dataset Research and Selection

The project requires a multilingual conversational dataset suitable for training all three neural dialogue generation architectures.

The dataset selection criteria were:

- Support for at least two languages.
- Availability of conversational text.
- Contextually related dialogue turns.
- Sufficient training samples.
- Multi-turn dialogue support.
- Suitability for context–response extraction.
- Accessibility and reproducibility.
- Acceptable data quality.
- Clear licensing and usage conditions.
- Practical computational requirements.

Several candidate datasets were considered.

| Dataset | Languages | Initial Assessment |
|---|---|---|
| DailyDialog | English | Insufficient multilingual coverage alone |
| Wizard of Wikipedia | English | Knowledge-grounded dialogue; multilingual extension required |
| Alexandria | English and Arabic dialects | Suitable bilingual structure but limited Egyptian subset |
| XDailyDialog | English, German, Italian, Chinese | Suitable dialogue dataset but does not support Arabic |
| Anees | English and Arabic | Large multi-turn dataset suitable for technical investigation |

English and Arabic were preferred because they provide a meaningful multilingual demonstration and allow the team to analyze dialogue generation across different writing systems.

---

# 5. First Dataset Investigation — Alexandria

**Status: Completed as a candidate dataset investigation**

## 5.1 Dataset Source

Dataset name: Alexandria

Source:

https://huggingface.co/datasets/UBC-NLP/alexandria

Selected configuration: `EG`

The selected subset contains English conversations and corresponding Egyptian Arabic translations.

The dataset was successfully downloaded using the Hugging Face Datasets library.

Notebook:

`notebooks/01_dataset_exploration.ipynb`

## 5.2 Dataset Structure

The following fields were identified:

| Field | Description |
|---|---|
| conv_id | Unique conversation identifier |
| country | Country identifier |
| domain | Conversation topic |
| dialect | Arabic dialect |
| participants | Conversation participant roles |
| english_conversation | English dialogue turns |
| dialectal_conversation | Arabic dialogue turns |
| translator_id | Translator identifier |
| reviewer_id | Reviewer identifier |

Each dialogue turn contains:

- Speaker.
- Text.
- Direction.
- Turn order.

This structure supports conversation-level processing and bilingual alignment.

## 5.3 Dataset Statistics

| Split | Original Conversations | English Turns | Arabic Turns |
|---|---:|---:|---:|
| Training | 982 | 3,108 | 3,108 |
| Validation | 352 | 1,113 | 1,113 |
| Testing | 366 | 1,118 | 1,118 |
| Total | 1,700 | 5,339 | 5,339 |

Total bilingual conversation versions: 3,400.

Total dialogue turns across both languages: 10,678.

The dataset was perfectly balanced between the two languages in terms of conversation and turn counts.

## 5.4 Domain Distribution

The training dataset contained 11 conversational domains.

| Domain | Training Conversations |
|---|---:|
| Professional and workplace | 103 |
| Construction and real estate | 102 |
| Logistics and transportation | 101 |
| Tourism and hospitality | 99 |
| Energy and resources | 95 |
| Everyday and social | 95 |
| Agriculture and farming | 91 |
| Legal and financial | 84 |
| Education and academia | 77 |
| Commerce and transactions | 74 |
| Healthcare and medical | 61 |

A domain distribution visualization was generated using Matplotlib and Seaborn.

The results showed relatively balanced coverage across multiple domains.

## 5.5 Conversation Length Analysis

| Statistic | Value |
|---|---:|
| Minimum Turns | 2 |
| Maximum Turns | 4 |
| Mean Turns | 3.165 |
| Median Turns | 3 |
| Standard Deviation | 0.792 |

A histogram was generated to visualize conversation lengths.

The analysis revealed that conversations were relatively short, limiting the ability to learn extended dialogue context.

## 5.6 Data Quality Analysis

The following checks were performed across all three splits:

| Quality Check | Result |
|---|---:|
| Missing Values | 0 |
| Duplicate Conversation IDs | 0 |
| Empty Conversations | 0 |
| Empty Texts | 0 |
| Mismatched English/Arabic Turn Counts | 0 |
| Train/Validation ID Overlap | 0 |
| Train/Test ID Overlap | 0 |
| Validation/Test ID Overlap | 0 |

The results demonstrated strong structural consistency.

However, the absence of duplicate IDs does not independently prove the absence of duplicated or semantically equivalent text.

## 5.7 Potential Context–Response Samples

Potential samples were calculated by treating each turn after the first as a target response.

| Split | English Pairs | Arabic Pairs | Total Pairs |
|---|---:|---:|---:|
| Training | 2,126 | 2,126 | 4,252 |
| Validation | 761 | 761 | 1,522 |
| Testing | 752 | 752 | 1,504 |
| Total | 3,639 | 3,639 | 7,278 |

## 5.8 Dataset Selection Decision

Although Alexandria demonstrated good structural quality and bilingual consistency, the Egyptian subset presented significant limitations:

- Only 982 original training conversations.
- Only 4,252 potential bilingual training samples.
- Conversations limited to two to four turns.
- Limited opportunities to learn long conversational dependencies.
- Originally designed primarily for machine translation.

This training size was considered relatively small for the planned LSTM and Transformer models trained from scratch.

Consequently, Alexandria EG was not selected as the primary dataset.

The notebook and analysis results were preserved as evidence of the dataset selection process.

---

# 6. Second Dataset Investigation — Anees

**Status: Technically selected and processed; academic/training/team-sharing permission subsequently reported obtained (see Section 36)**

## 6.1 Dataset Source

Dataset name: Anees.

Official repository:

https://github.com/aashrafh/anees-dataset

Anees was investigated because it provides English and Arabic multi-turn conversations and a substantially larger number of conversational records.

According to the repository documentation, the dataset combines conversational material from four established dialogue datasets:

- DailyDialog.
- EmpatheticDialogues.
- PersonaChat.
- BlendedSkillTalk.

These datasets cover everyday conversations, personal interests, emotional situations, empathy, and general conversational interactions.

The Arabic portion was produced using machine translation.

## 6.2 Dataset Acquisition

The repository was successfully cloned using:

`git clone --depth 1 https://github.com/aashrafh/anees-dataset.git data/raw/anees`

The repository download was approximately 47.10 MiB.

The following files were identified:

- data/raw/anees/
  - README.md
  - dataset/
    - en/
      - train_ids.json
      - train_utters.json
      - valid_ids.json
      - valid_utters.json
    - ar/
      - train_ids.json
      - train_utters.json
      - valid_ids.json
      - valid_utters.json

The `utters.json` files contain conversational text.

The `ids.json` files contain tokenized representations associated with the original project. They are not currently used as conversation identifiers or as the training representation for our models.

Using the raw text files allows each project model to apply its own appropriate tokenizer.

## 6.3 File Size Analysis

| Language | File | Size (MiB) |
|---|---|---:|
| Arabic | train_ids.json | 31.90 |
| Arabic | train_utters.json | 38.94 |
| Arabic | valid_ids.json | 5.83 |
| Arabic | valid_utters.json | 7.15 |
| English | train_ids.json | 34.02 |
| English | train_utters.json | 26.79 |
| English | valid_ids.json | 6.25 |
| English | valid_utters.json | 4.94 |

The four raw conversational text files were successfully loaded using Python's JSON library.

## 6.4 Dataset Structure Inspection

Each conversational text file contains a Python list.

Each element represents a conversation, and each conversation contains a list of textual dialogue turns.

Illustrative example:

- Turn 1: Hello, how are you?
- Turn 2: I am doing well, thank you.
- Turn 3: What are you doing today?
- Turn 4: I am studying for my exam.

The availability of raw multi-turn conversational text makes the dataset suitable for extracting context–response training examples.

---

# 7. Anees Exploratory Data Analysis

**Status: Completed — Initial EDA**

Notebook:

`notebooks/02_anees_exploration.ipynb`

## 7.1 Actual Dataset Statistics

The downloaded files were analyzed directly instead of relying exclusively on the published dataset statistics.

| Split | Conversations | Total Turns | Average Turns | Maximum Turns |
|---|---:|---:|---:|---:|
| English Train | 52,610 | 461,449 | 8.77 | 49 |
| English Validation | 9,286 | 81,694 | 8.80 | 31 |
| Arabic Train | 52,613 | 461,481 | 8.77 | 49 |
| Arabic Validation | 9,287 | 81,699 | 8.80 | 31 |
| Total | 123,796 | 1,086,323 | — | 49 |

The total conversation count includes both language versions and should not be interpreted as the number of unique independent conversations.

The Arabic and English datasets are approximately balanced in size.

## 7.2 Potential Training Samples

The number of potential context–response pairs was calculated as the number of turns minus one for each valid conversation length.

| Split | Potential Pairs |
|---|---:|
| English Training | 408,839 |
| Arabic Training | 408,868 |
| English Validation | 72,408 |
| Arabic Validation | 72,412 |
| Total | 962,527 |

Potential bilingual training samples before cleaning: **817,707**.

These are theoretical counts before invalid record removal, duplicate removal, final splitting, and context-length filtering.

They do not represent the final processed dataset size.

## 7.3 Comparison with Alexandria

| Criterion | Alexandria EG | Anees |
|---|---:|---:|
| Original English Training Conversations | 982 | 52,610 |
| Potential Bilingual Training Pairs | 4,252 | 817,707 |
| Average Training Turns | 3.16 | 8.77 |
| Maximum Training Turns | 4 | 49 |
| English Support | Yes | Yes |
| Arabic Support | Yes | Yes |
| Arabic Variety | Egyptian Arabic | Machine-translated Arabic |
| Multi-turn Dialogue | Limited | Extensive |
| Existing Test Split | Yes | No |

Anees provides approximately 192 times more potential bilingual training samples than Alexandria EG.

The larger number of conversations and longer dialogue sequences make Anees a stronger technical candidate for training recurrent and Transformer-based dialogue generation architectures.

---

# 8. Anees Data Quality Investigation

**Status: Completed — Initial Structural and Quality Checks**

Despite its larger size, Anees contains several data quality issues.

## 8.1 Invalid Conversations

A conversation was considered structurally invalid if:

- It was not represented as a list.
- It contained fewer than two turns.
- One or more turns were not strings.
- One or more turns contained empty text.

Results:

| Split | Invalid Conversations |
|---|---:|
| English Training | 14 |
| English Validation | 0 |
| Arabic Training | 14 |
| Arabic Validation | 2 |
| Total | 30 |

Invalid conversations were marked for removal.

## 8.2 Initial Duplicate Detection

The initial duplicate detection procedure normalized whitespace and compared complete conversation sequences.

| Split | Duplicate Conversations |
|---|---:|
| English Training | 766 |
| English Validation | 16 |
| Arabic Training | 813 |
| Arabic Validation | 20 |

These duplicates could negatively affect training diversity and cause the models to memorize repeated conversational patterns.

## 8.3 Initial Within-language Data Leakage Detection

Complete normalized conversation sequences were compared between the original training and validation sets.

| Language | Train/Validation Overlap |
|---|---:|
| English | 218 |
| Arabic | 232 |

This confirmed the existence of duplicated conversations across the original training and validation splits.

If left unresolved, these duplicates could inflate validation performance and reduce the reliability of model comparisons.

## 8.4 Arabic Translation Quality Inspection

Ten Arabic conversations were randomly sampled using random seed 42.

The Arabic text was manually inspected to assess its readability and conversational naturalness.

Several translation limitations were identified:

- Literal translation of English expressions.
- Unnatural Arabic sentence structures.
- Incorrect pronoun and gender handling.
- Contextually inappropriate word choices.
- Occasional changes to the intended meaning.
- Missing information in some translated utterances.

Examples:

| English Expression | Arabic Dataset Output | Issue |
|---|---|---|
| All right. | كل الحق. | Literal and unnatural translation |
| I feel very negative. | أشعر بإيجابية شديدة | Reversal of the original sentiment |
| Fingers crossed. | الأصابع متقاطعة | Literal translation of an idiom |

The Arabic dataset should therefore be described as machine-translated Arabic, generally closer to Modern Standard Arabic than Egyptian Arabic.

The manual inspection was qualitative and limited in size. It does not provide a statistically representative translation accuracy estimate.

Translation quality remains an important dataset limitation.

---

# 9. Data Cleaning and Normalization

**Status: Completed — Initial Cleaning**

A reusable cleaning function was implemented to process all four conversational datasets.

## 9.1 Applied Cleaning Operations

The cleaning pipeline performs:

1. Conversation structure validation.
2. Removal of conversations containing fewer than two turns.
3. Validation of individual text fields.
4. Removal of conversations containing empty or invalid turns.
5. Unicode NFC normalization.
6. Leading and trailing whitespace removal.
7. Repeated whitespace normalization.
8. Conversation-level duplicate detection.
9. Case-insensitive duplicate comparison using case folding.
10. Assignment of traceable conversation identifiers.
11. Preservation of the original conversation index and split.

Punctuation and stop words were intentionally retained.

Dialogue generation requires meaningful grammatical and conversational structures. Removing punctuation or stop words indiscriminately could negatively affect the quality of generated responses.

## 9.2 Conversation Metadata

Each cleaned conversation contains:

- `conversation_id`
- `original_index`
- `language`
- `original_split`
- `turns`

The original index is preserved for traceability but is not treated as a reliable bilingual alignment identifier.

## 9.3 Cleaning Results

| Split | Original | Invalid Removed | Duplicates Removed | Remaining |
|---|---:|---:|---:|---:|
| English Train | 52,610 | 14 | 778 | 51,818 |
| English Validation | 9,286 | 0 | 17 | 9,269 |
| Arabic Train | 52,613 | 14 | 813 | 51,786 |
| Arabic Validation | 9,287 | 2 | 20 | 9,265 |

The final cleaning procedure identified slightly more English duplicates than the initial investigation because Unicode normalization and case folding were included.

---

# 10. Within-language Data Leakage Removal

**Status: Completed — Exact Full-conversation Leakage**

The original validation conversations were preserved, while matching conversations were removed from the corresponding training sets.

This prevents the exact normalized full conversations detected by the implemented comparison method from appearing in both training and validation.

## 10.1 Leakage Removal Results

| Language | Training Before Removal | Leakage Removed | Training After Removal |
|---|---:|---:|---:|
| English | 51,818 | 224 | 51,594 |
| Arabic | 51,786 | 232 | 51,554 |

A total of 456 training records were removed due to exact normalized conversation overlap with the validation data.

## 10.2 Cleaned Dataset Summary

| Split | Clean Conversations |
|---|---:|
| English Training | 51,594 |
| Arabic Training | 51,554 |
| English Validation | 9,269 |
| Arabic Validation | 9,265 |
| Total | 121,682 |

Additional statistics:

| Metric | Result |
|---|---:|
| Original Conversation Records | 123,796 |
| Invalid Records Removed | 30 |
| Within-split Duplicates Removed | 1,628 |
| Train/Validation Leakage Removed | 456 |
| Total Removed Records | 2,114 |
| Retained Records | 121,682 |
| Retention Rate | 98.29% |

## 10.3 Cleaning Verification

Python assertions were implemented to verify the cleaning results.

| Verification | English | Arabic |
|---|---|---|
| Duplicate Training Conversations | 0 | 0 |
| Duplicate Validation Conversations | 0 | 0 |
| Exact Train/Validation Conversation Overlap | 0 | 0 |
| Verification Status | PASS | PASS |

All implemented checks passed.

However, these results only confirm the removal of exact normalized full-conversation duplicates within each language.

They do not guarantee the absence of:

- Translated duplicates across languages.
- Paraphrased conversations.
- Partially duplicated conversations.
- Duplicated context–response pairs.
- Near-duplicate conversational content.

The subsequent semantic-risk investigation and sample-level verification are documented below.

---

# 11. Bilingual Alignment Investigation

**Status: Completed — Alignment Problem Identified**

## 11.1 Identified Count Discrepancies

The original Arabic and English datasets contain different numbers of conversational records.

| Split | English | Arabic | Difference |
|---|---:|---:|---:|
| Training | 52,610 | 52,613 | 3 |
| Validation | 9,286 | 9,287 | 1 |

This raised concerns regarding whether conversations in the two language files were aligned using identical positional indices.

## 11.2 Conversation Length Alignment Test

The number of turns at corresponding English and Arabic indices was compared.

| Split | Matching Turn Counts | Match Percentage |
|---|---:|---:|
| Training | 37,519 | 71.32% |
| Validation | 5,419 | 58.36% |

The results showed that many conversations at identical indices have different numbers of turns.

Matching turn counts alone cannot establish semantic alignment.

## 11.3 Manual Bilingual Inspection

Five positions from the original training set and five positions from the validation set were manually inspected.

Some corresponding indices contained translations of the same conversation, especially near the beginning of the files.

However, many later positions contained completely unrelated conversations.

For example:

- Training index 0 contained corresponding English and Arabic conversations.
- Training index 13,152 contained corresponding conversations with translation errors.
- Training index 26,305 contained unrelated conversations.
- Training index 39,457 contained different conversations.
- Training index 52,609 contained different conversational topics.

Similar inconsistencies were observed in the validation files.

## 11.4 Main Conclusion

The English and Arabic dataset files cannot be reliably aligned using positional indices alone.

This is not a direct obstacle to same-language dialogue generation because the models do not require translation pairs.

However, it introduces a significant cross-language leakage risk.

For example, an English conversation could appear in the training set while its Arabic translation appears in the test set.

This could expose multilingual models to semantically equivalent content during training and compromise evaluation independence.

Therefore, a content-based approach is required to investigate potential bilingual duplicates.

---

# 12. Cross-language Semantic Similarity

**Status: Embedding Model Loaded and Initial Tests Completed**

## 12.1 Selected Embedding Model

Model:

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

Source:

https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

This pretrained multilingual sentence embedding model was selected to represent English and Arabic text in a shared semantic vector space.

At this initial stage the embedding model was used for dataset quality investigation and potential leakage detection. It was later reused as an evaluation-only semantic similarity instrument (Section 43).

It is not the Seq2Seq dialogue generation model and will not replace the required student-implemented neural architecture.

## 12.2 Semantic Similarity Method

The initial planned approach (subsequently implemented in Sections 18–24) consisted of:

1. Converting conversational text into multilingual embeddings.
2. Normalizing the resulting embedding vectors.
3. Computing cosine similarity between embeddings.
4. Identifying candidate conversations with high semantic similarity.
5. Reviewing potential translated or duplicated conversations.
6. Using verified or conservatively grouped candidates during final dataset splitting.

For normalized embeddings, cosine similarity can be calculated using the dot product of the vectors.

A high cosine similarity indicates semantic resemblance but does not independently prove that two conversations are translations or duplicates.

## 12.3 Additional Library Installation

The following libraries were installed:

- Sentence Transformers.
- Transformers.
- Scikit-learn.
- SciPy.
- Tokenizers.
- Safetensors.

PyTorch and CUDA were tested again after installation.

Results:

- PyTorch: 2.11.0+cu128.
- CUDA Available: True.

The additional library installation did not prevent PyTorch from detecting CUDA.

---

# 13. Disk Storage Issue and Resolution

During the initial download of the multilingual embedding model, the process failed with:

`There is not enough space on the disk. (os error 112)`

The failure occurred while downloading the approximately 471 MB model weights.

The root cause was insufficient local disk storage rather than an issue with the model architecture or CUDA.

## 13.1 Storage Investigation

| Metric | Result |
|---|---:|
| Available Disk Space Before Cleaning | Approximately 0 GB |
| Used Disk Space Before Cleaning | 452.01 GB |

The device had only one filesystem drive available.

## 13.2 Applied Solution

The following files were removed:

- The downloaded PyTorch installation wheel, after successful installation and integrity verification.
- Pip's cached installation files.

The pip cache cleanup removed approximately 576.6 MB of cached files.

The installed PyTorch environment, project notebooks, and raw datasets were preserved.

## 13.3 Storage After Cleaning

| Metric | Result |
|---|---:|
| Used Disk Space | 448.92 GB |
| Available Disk Space | 3.09 GB |
| Approximate Recovered Space | 3.09 GB |

These measurements were recorded before the successful embedding model download.

The 3.09 GB reading was an intermediate recovery measurement, not the current value. A later local disk cleanup was reported in the conversation, with 87.16 GB free; no fresh local measurement is included in the latest notebook.

## 13.4 Embedding Model Recovery

After recovering disk space, the embedding model download was attempted again.

The model weights and tokenizer files were successfully downloaded.

Final output:

`Device: cuda`

`Embedding Model Loaded Successfully`

The embedding model successfully loaded on the NVIDIA RTX 2050 GPU.

---

# 14. Semantic Similarity Sanity Testing

**Status: Completed**

## 14.1 Controlled Multilingual Examples

The embedding model was first evaluated using simple English and Arabic sentences with known semantic relationships.

| English Sentence | Compared Sentence | Similarity |
|---|---|---:|
| How are you today? | كيف حالك اليوم؟ | 0.993 |
| I enjoy reading books. | أنا أحب قراءة الكتب. | 0.974 |
| How are you today? | I enjoy reading books. | 0.213 |
| How are you today? | The weather is very cold. | 0.030 |
| I enjoy reading books. | The weather is very cold. | -0.022 |

A semantic similarity heatmap was generated using Seaborn.

The controlled examples demonstrated that:

- Semantically equivalent sentences in different languages received high similarity scores.
- Unrelated sentences received substantially lower scores.
- The embedding model was operational and suitable for further investigation.

These controlled examples were used as a sanity check, not as a formal evaluation of translation matching accuracy.

## 14.2 Actual Anees Conversation Testing

The model was subsequently tested using five previously inspected conversation indices from the original Anees training files.

The first three dialogue turns of each conversation were concatenated and encoded.

| Conversation Index | Cosine Similarity | Interpretation |
|---|---:|---|
| 0 | 0.7803 | Corresponding conversations |
| 13,152 | 0.7448 | Corresponding conversations with translation errors |
| 26,305 | 0.0999 | Unrelated conversations |
| 39,457 | 0.5649 | Different conversations with some general similarity |
| 52,609 | 0.1519 | Unrelated conversations |

The results demonstrate that semantic similarity can help distinguish corresponding conversations from unrelated ones.

However, the score of 0.5649 for different conversations also demonstrates that topical resemblance does not necessarily establish translation equivalence.

## 14.3 Conclusions at the Initial Sanity-Test Stage (Historical)

The initial semantic similarity experiments were successful.

Nevertheless:

- Only a small number of conversations have been tested.
- No final similarity threshold has been selected.
- No full-dataset semantic matching operation has been performed.
- No cross-language leakage removal has been completed.
- Matching precision and recall have not yet been measured.
- Longer conversational contexts may require special handling due to the embedding model's maximum input length.

These were the limitations at the initial sanity-test milestone. The subsequent calibration and full-corpus candidate scoring are documented in Sections 17–21.

---

# 15. Current Dataset Selection Decision

Based on the technical investigation, Anees has been selected as the primary candidate for the multilingual dialogue generation project.

| Configuration | Current Decision |
|---|---|
| Dataset | Anees |
| Language 1 | English |
| Language 2 | Arabic |
| Arabic Variety | Machine-translated Arabic |
| Domain | Open-domain conversation |
| Dialogue Type | Multi-turn |
| Training Representation | Context–Response Pairs |
| Traditional Model | Seq2Seq LSTM with Attention |
| Dataset Split Random Seed | 42 |
| Final Dataset Approval | Technical freeze and handover verification passed; internal academic use/training/sharing permission reported obtained |

The reasons for preferring Anees are:

- Significantly larger dataset size.
- Availability of raw conversational text.
- Approximately balanced English and Arabic coverage.
- Longer conversational sequences.
- Suitability for training models from scratch.
- Support for context-aware dialogue generation.
- Accessibility through a public repository.

The dataset is now the shared technical baseline. Hana reports obtaining permission for academic use, model training and team sharing; public redistribution is not confirmed. Semantic screening still has residual limitations, independently of permission.

---

# 16. Hybrid Development Strategy

**Status: Implemented for data engineering, pilot/scale/full training, tuning and evaluation; local inference packaging pending**

Due to local storage limitations and the GPU's 4 GB VRAM, a hybrid development workflow has been selected.

The existing local environment will be preserved, while computationally intensive operations will be performed using Google Colab when suitable resources are available.

## 16.1 VS Code Responsibilities

VS Code will continue to be used for:

- Source code development.
- Local model implementation.
- Small-scale debugging.
- Notebook organization.
- Documentation.
- Lightweight inference testing.
- Final integration support.

## 16.2 Google Colab Responsibilities

Google Colab will be used for:

- Full-scale multilingual embedding generation.
- Cross-language similarity search.
- Potential leakage detection.
- Dataset splitting and processing.
- Large-scale model training.
- Hyperparameter experiments.
- Model evaluation.
- Computationally intensive operations.

A GPU runtime will be selected when available.

Google Colab GPU availability and session duration are not guaranteed, so the pipeline must support reproducibility, intermediate saving, and session recovery.

## 16.3 Persistent Storage

Google Drive has been used for intermediate embeddings, candidate results, manifests, processed data, experiment configurations, pilot/scale/full/tuned training and evaluation artifacts. It remains the persistent backup location:

- Intermediate embeddings.
- Candidate alignment results.
- Cleaned dataset manifests.
- Processed dataset files, subject to licensing.
- Experiment configurations.
- Training logs.
- Model checkpoints.
- Evaluation results.

Colab runtime storage is temporary. Important outputs must be saved persistently before runtime termination.

Migration to Colab was completed. CPU sessions were used for initial experiments and recovery; a Tesla T4 session was subsequently verified and used for full embeddings, retrieval, and candidate scoring. See Section 17.

---

# 17. Google Colab Migration and Runtime Recovery

**Status: Completed for the dataset pipeline**  
**Notebook evidence:** positions 1–8, 21–24, 54–55, 69–78.

The notebook was moved from the local Windows environment to Colab. The raw repository was cloned under `/content/anees`, and the persistent project root was created at `/content/drive/MyDrive/Multilingual_Dialogue_Generation`. The four utterance files were reloaded with UTF-8-compatible decoding and the cleaning results were reproduced.

| Component | Recorded CPU session | Final GPU session |
|---|---|---|
| PyTorch | 2.14.1+cpu | 2.14.1+cu130 |
| CUDA available | False | True |
| GPU | Not allocated | Tesla T4 |
| CUDA build | CPU-only | 13.0 |
| Driver | — | 580.82.07 |
| GPU memory | — | 15,360 MiB (14.56 GiB reported by torch) |
| Runtime free disk | 106.89 GB | 112.33 GB |

The CPU-session package check reported Transformers 5.24.0, Sentence Transformers 5.7.0 and scikit-learn 1.6.1. These are historical cloud measurements, not a frozen environment specification for every session. Sentence Transformers was installed in the fresh GPU runtime; Numba was installed for accelerated scoring. The final GPU library versions should be captured explicitly for reproducibility.

## 17.1 Problems and resolutions

- A clone command reported that `/content/anees` already existed. The existing data directory was usable; recovery checks avoided unnecessary cloning when it existed.
- Colab disconnected and lost Python variables. A recovery cell restored normalized conversations and asserted the four expected cleaned counts (51,594 English train, 51,554 Arabic train, 9,269 English valid, 9,265 Arabic valid). Six saved calibration result tables were restored from Drive.
- GPU selection in the UI did not initially correspond to an allocated GPU: `nvidia-smi` was unavailable and PyTorch was a CPU build. After reconnecting to a T4 runtime, `nvidia-smi` and `torch.cuda.is_available()` confirmed actual GPU access. Reinstalling PyTorch was not necessary.
- Executing a manifest-writing cell after a restart produced `NameError: filtered_conversations is not defined`. The correct recovery procedure was to reconstruct `dataset_v1` from the retained and poor-quality manifests, not repeat the entire audit.

## 17.2 Persistence and recovery procedure

1. Mount Drive and restore the cleaned raw conversations (position 54).
2. Reconstruct `dataset_v1` from persistent quality manifests (position 69).
3. Verify the GPU (70/77–78) and load the embedding model (72), installing Sentence Transformers if needed (71).
4. Restore/check configuration and function definitions (73–75). Resume full generation at 76 only if embedding shards are missing or invalid.
5. For later stages, load saved retrieval/scoring manifests instead of repeating completed GPU work. Positions 90 and 95 restore the subsequent stages; positions 99–100 prepare extraction. Reusing existing outputs is preferred when their configuration and hashes match.

The latest notebook contains historical CPU results, earlier execution counters, and a failed redundant clone alongside successful later GPU outputs. It is an experimental history, not yet a clean restart-and-run-all release notebook.

---

# 18. Semantic Matching Calibration — Prefix Baseline

**Status: Experimental calibration completed; labels require independent human verification**  
**Notebook evidence:** positions 25–36.

The initial alignment investigation established that equal indices cannot be treated as translation IDs. A retrieval-based calibration was therefore designed using a multilingual MiniLM embedding model, with first-three-turn concatenation, normalized 384-dimensional vectors, and cosine similarity.

## 18.1 Calibration construction

- Five anchor indices (0, 13,152, 26,305, 39,457, 52,609) and 15 additional randomly selected English training conversations; seed 42.
- Arabic candidate pool: union of available indices within ±100 of each query and 500 randomly selected Arabic training indices; sorted and deduplicated.
- 20 English queries, 4,060 Arabic candidate conversations, and a 20 × 4,060 similarity matrix.
- For each query, retain two strongest semantic candidates, the same-index candidate where available, and one random candidate, avoiding duplicate choices.
- 70 selected pairs: 40 top semantic matches, 10 additional same-index candidates, 20 random candidates.
- Binary labels: 20 positive and 50 negative, assigned through AI-assisted review/explicit pair-ID lists. These labels are not an independently human-verified gold standard.

| Candidate type | Count | Mean cosine similarity |
|---|---:|---:|
| Top semantic match | 40 | 0.758735 |
| Same index | 10 | 0.278008 |
| Random candidate | 20 | 0.173300 |

Thresholds from 0.50 to 0.95 inclusive were swept in increments of 0.01 using precision, recall, F1, accuracy and confusion-matrix counts. The best observed prefix-baseline F1 occurred at 0.74.

| Threshold | Precision | Recall | F1 | Accuracy | TP | TN | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.74 | 82.61% | 95.00% | 88.37% | 92.86% | 19 | 46 | 4 | 1 |

Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = harmonic mean of precision and recall. The baseline was useful for retrieving candidates but could confuse topic similarity with actual correspondence and ignore later turns. Saved outputs include calibration pair/review tables, indices, embeddings, threshold curves and candidate-type similarity visualizations in `experiments/semantic_calibration/`.

---

# 19. Improved Ordered Turn-Level Matching

**Status: Implemented and experimentally evaluated**  
**Notebook evidence:** positions 37–53.

## 19.1 Algorithm

Rather than embed only the first three turns, the improved method embeds every turn independently and compares two conversations using a monotonic alignment. For normalized vectors u_i and v_j, define S(i,j) = clip(u_i · v_j, 0, 1). With D(0,j) = D(i,0) = 0:

```text
D(i,j) = max(D(i-1,j), D(i,j-1), D(i-1,j-1) + S(i,j))
score(A,B) = D(n,m) / max(n,m)
```

The recurrence permits skipping unmatched turns or matching one turn from each dialogue in order. Dividing by the longer conversation length penalizes unmatched material; it does not explicitly penalize a gap beyond this normalization. The score ranges from 0 to 1. Matching is O(nm) after similarity computation. This is a screening similarity, not a translation accuracy metric. Positive but weak turn-level matches can accumulate, and generic dialogues may receive high scores.

Calibration required 1,371 turn occurrences and 871 unique turn texts. A cache of 871 × 384 normalized vectors reduced repeated encoding. The same 70 labeled pairs were rescored.

| Method | Threshold | Precision | Recall | F1 | Accuracy | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prefix baseline | 0.74 | 82.61% | 95.00% | 88.37% | 92.86% | 19 | 46 | 4 | 1 |
| Ordered turn DP | 0.50 | 100% | 100% | 100% | 100% | 20 | 50 | 0 | 0 |

Thresholds 0.50–0.59 all achieved the same perfect observed calibration classification. The selected operating point was 0.50 to favor sensitive screening. This is not a validated universal threshold.

## 19.2 Additional query-set evaluation

A second sample used seed 123, 30 English training queries not used in the calibration, and a pool of 5,995 Arabic candidates (±100 index neighborhoods plus 1,000 random candidates, excluding Arabic candidates previously selected into calibration pairs). Three top prefix matches and a random candidate per query yielded 120 pairs. Another 1,082 unique turn texts were encoded. The notebook assigned 31 positive and 89 negative labels using explicit pair IDs and compared the frozen thresholds.

| Method | Threshold | Precision | Recall | F1 | Accuracy | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prefix baseline | 0.74 | 81.08% | 96.77% | 88.24% | 93.33% | 30 | 82 | 7 | 1 |
| Ordered turn DP | 0.50 | 100% | 100% | 100% | 100% | 31 | 89 | 0 | 0 |

29 of 30 queries had at least one labeled match in the retrieved set (96.67% observed candidate coverage); index 6320 had no labeled retrieved match. Query 9702 had three labeled matches, showing possible one-to-many correspondence. Coverage is not full-corpus retrieval recall; the true number of matches is unknown.

## 19.3 Interpretation and label provenance

The apparent perfect scores apply only to these selected, AI-assisted labels. They do not establish generalization or unbiased accuracy, especially since predictions were available before labels were entered. The query-level separation is real but does not constitute an independently blinded human evaluation. A comparison of the supplied CSV versions found that `independent_validation_review (1).csv` differs from `independent_validation_labeled.csv` at two of 120 English/Arabic index pairs, whereas `independent_validation_review.csv` and `independent_validation_review(1).csv` match the labeled file's index pairs. Pair-ID-only label reuse is unsafe across regenerated candidate tables. Future review should join on both original indices, split and text fingerprint; reviewers should be blinded to scores. No separate same-language threshold calibration was completed.

Artifacts: `improved_calibration.csv`, `improved_threshold_results.csv`, `method_comparison.csv`, `improved_matching_errors.csv`, `independent_validation_review.csv`, `independent_validation_labeled.csv`, `independent_evaluation_results.csv`, `candidate_retrieval_summary.csv` and comparison plots. Treat the observed metrics as exploratory, not as dialogue-generation metrics.

---

# 20. Dataset Quality Audit and Targeted Quarantine

**Status: Completed as a heuristic and AI-assisted quality screen**  
**Notebook evidence:** positions 56–69.

## 20.1 Automated audit

All 103,148 initially cleaned training conversations were inspected. The rules counted:

- Wrong-script turns: fewer than 50% of alphabetic characters belong to the expected Unicode Arabic or Latin script, evaluated only for turns with at least five letters.
- Repeated turns: count of case-folded duplicate utterances within a conversation.
- Corrupted turns: presence of U+FFFD (Unicode replacement character).
- Excessive word repetition: at least ten regex word tokens and a most-frequent token comprising at least 40% of the turn.
- Turn counts and whitespace-based average/maximum word lengths. Any of the four issue types set the review flag.

| Metric (conversations unless specified) | Arabic train | English train |
|---|---:|---:|
| Audited | 51,554 | 51,594 |
| Wrong script | 138 | 0 |
| Repeated turns | 390 | 316 |
| Corrupted characters | 0 | 30 |
| Word repetition | 428 | 4 |
| Any flag | 939 | 350 |
| Flag rate | 1.82% | 0.68% |
| Mean turns | 8.79 | 8.79 |
| Mean words per turn | 9.25 | 11.85 |

The union of flagged training conversations was 1,289; flag categories may overlap. A flag is a review signal, not a proven quality defect. Repeated short turns can be legitimate dialogue.

## 20.2 Qualitative AI-assisted audit

Seed 2026 selected 100 Arabic and 50 English training conversations. The exported review CSV was annotated with ordinal quality scores (0 poor, 1 acceptable, 2 good), then reimported. The audit was AI-assisted rather than a blinded human rating study.

| Language | Reviewed | Poor | Acceptable | Good | Acceptable + good |
|---|---:|---:|---:|---:|---:|
| Arabic | 100 | 22 (22%) | 64 (64%) | 14 (14%) | 78% |
| English | 50 | 2 (4%) | 19 (38%) | 29 (58%) | 96% |

Translation awkwardness, disconnected replies, malformed wording, and coherence problems appeared among the poor ratings. None of the 24 poor-rated conversations was detected by the strong exclusion filters. Consequently, absence of a heuristic flag cannot be interpreted as high translation quality. The 78% and 96% figures are descriptive of this small reviewed sample, not verified population accuracy estimates.

## 20.3 Filtering both original splits

The strong rules were applied to all 121,682 cleaned records, not just training. Wrong script, corrupted characters and excessive repetition triggered quarantine; repeated turns alone did not. The raw data were preserved.

| Reason | Excluded |
|---|---:|
| Excessive word repetition | 508 |
| Wrong script | 155 |
| Corrupted characters | 35 |
| Wrong script + excessive word repetition | 4 |
| **Total** | **702** |

| Language / split | Before | After strong rules | Excluded | After additional AI-assisted quarantine |
|---|---:|---:|---:|---:|
| Arabic train | 51,554 | 50,991 | 563 | 50,969 |
| Arabic valid | 9,265 | 9,165 | 100 | 9,165 |
| English train | 51,594 | 51,560 | 34 | 51,558 |
| English valid | 9,269 | 9,264 | 5 | 9,264 |
| **Total** | **121,682** | **120,980** | **702** | **120,956** |

The 24 additional poor-rated training conversations were provisionally removed by conversation ID (22 Arabic, 2 English). This is a reversible conservative choice, pending human review, not a confirmed labeling outcome. The resulting `dataset_v1` contains 102,527 train and 18,429 original-validation conversations.

Artifacts: `experiments/dataset_quality_audit/{automated_quality_audit.csv,quality_summary.csv,qualitative_review.csv,qualitative_review_ai_assisted.csv,qualitative_summary.csv}`; `experiments/quality_filtering/{retained_conversations.csv,excluded_conversations.csv,filtering_summary.csv,known_poor_quality_review.csv,provisional_quality_quarantine.csv,dataset_v1_manifest.csv}`. A unique-ID assertion and count assertion passed when reconstructing dataset v1.

---

# 21. Full-Dataset Embedding Generation and Candidate Retrieval

**Status: Completed**  
**Notebook evidence:** positions 70–82.

## 21.1 Encoding configuration

The GPU model used `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensions, maximum sequence length 128 tokens, normalized vectors, and encoding batches of 32. The records were sorted by stable conversation ID. Three representations were saved:

| Representation | Construction | Storage |
|---|---|---|
| Prefix | Concatenate up to the first three turns and encode | float32 |
| Pooled conversation | Mean of normalized individual turn vectors, then L2-normalize | float32 |
| Individual turns | Encode each distinct turn within a shard, reuse vectors for repeated turn text | float16 |

Per-shard turn offsets (int32) identify each dialogue's contiguous range in the turn bank. Float16 storage reduces disk footprint; the later scoring stage restores float32 and renormalizes the vectors. Prefix and individual-turn truncation at 128 tokens remain potential limitations.

Shards contained 512 conversations, with a smaller final shard. `config.json` records the dataset fingerprint, model name, dimension, maximum sequence length, shard size, three-turn prefix and pooling method. It checks equality before reuse. The dataset fingerprint was:

`e2bbe85e12b6bddbf3f1d46b693acf9b2b10dcf6d668fc7cefeb4d5efe31dfc0`

The configuration does not pin the precise embedding-model revision, library versions or all numerical settings. These should be recorded before claiming exact reproducibility.

## 21.2 Performance and persistence

| Metric | Recorded result |
|---|---:|
| GPU smoke-test conversations | 128 |
| Prefix / pooled test shape | (128, 384) each |
| Test turn vector shape | (1,206, 384) |
| Test duration | 1.89 s |
| Test throughput | 67.8 conversations/s |
| Complete embedding shards | 237/237 new; 0 recovered |
| Full generation duration | 12 min 34 s (reported terminal progress in conversation) |
| Verified prefix / pooled matrix | (120,956, 384) each |
| Total turn embeddings | 1,062,066 |
| Stored shard size | 1.113 GiB (notebook labels this GB) |
| Integrity | PASS |

Each shard is written to a temporary file and renamed only after writing. Resume checks compare expected IDs, shapes and offsets. A later complete integrity pass also checked finite values, order and global counts. Raw model computation was not repeated to perform verification. All 237 `.npz` shards and configuration are under `embeddings/full_dataset_v1/`.

## 21.3 Retrieval strategy

The 18,429 original-validation conversations were queried against each of the four language/split partitions using normalized dot-product top-k retrieval on GPU, query batch size 256. Both prefix and pooled matrices were used, and self-matches were masked. Cross-language searches retained 10 neighbors per representation; same-language searches retained 5. Training-to-training searches were deliberately not included because the main objective was evaluation independence.

| Query partition | Target partition | Queries | Prefix candidates | Pooled candidates |
|---|---|---:|---:|---:|
| EN valid | EN train | 9,264 | 46,320 | 46,320 |
| EN valid | EN valid | 9,264 | 46,320 | 46,320 |
| EN valid | AR train | 9,264 | 92,640 | 92,640 |
| EN valid | AR valid | 9,264 | 92,640 | 92,640 |
| AR valid | EN train | 9,165 | 91,650 | 91,650 |
| AR valid | EN valid | 9,165 | 91,650 | 91,650 |
| AR valid | AR train | 9,165 | 45,825 | 45,825 |
| AR valid | AR valid | 9,165 | 45,825 | 45,825 |

Canonical index ordering followed by pair deduplication eliminated duplicate retrievals from representations and reverse-direction searches.

| Retrieval result | Count |
|---|---:|
| Raw candidates | 1,105,740 |
| Duplicate pair entries removed | 176,886 |
| Unique candidate pairs | 928,854 |
| Cross-language pairs | 614,390 |
| Same-language pairs | 314,464 |

These are candidate **pairs**, not confirmed duplicates or individual conversations. Fixed top-k search may miss true equivalents. The eight retrieval NPZ files, `retrieval_config.json`, `embedding_manifest.csv` and `unique_candidate_pairs.csv` are saved under `experiments/candidate_retrieval_v1/`.

---

# 22. Full Candidate Scoring

**Status: Completed**  
**Notebook evidence:** positions 83–89.

The persisted turn vectors were loaded into a `(1,062,066, 384)` float32 GPU bank, normalized again, and indexed using per-conversation lengths and cumulative offsets. For batches of 512 candidate pairs, batched matrix multiplication computed padded cosine matrices, clipped to [0,1]. Numba JIT evaluated the same ordered DP recurrence on CPU using two rows of memory and the actual unpadded lengths. No new text embedding inference was needed.

Two unit cases verified identical ordered turns (score 1) and matching two turns against a three-turn conversation (score 2/3). A fixed-seed random sample of 2,048 candidate pairs checked finite scores, count and range after warm-up. The notebook reported 0.011 seconds, 193,187.03 pairs/s, minimum 0.058317143, maximum 0.9230769 and mean 0.2804737. This is a small warmed-up benchmark, not end-to-end sustained throughput. Both DP unit tests and candidate scoring test passed.

A SHA-256 candidate-array fingerprint and dataset fingerprint protect checkpoint reuse. All 928,854 pairs were scored in chunks of 20,000 (47 chunks, all newly generated). Each chunk contains aligned pairs and scores; temporary-file writes, shape/range/finite checks and exact pair-array comparisons enable recovery. Results were consolidated in `all_candidate_scores.csv` and the threshold summary exported.

| Threshold | Cross-language train–valid | Cross-language valid–valid | Same-language train–valid | Same-language valid–valid |
|---:|---:|---:|---:|---:|
| 0.50 | 12,205 | 11,209 | 11,672 | 2,523 |
| 0.60 | 5,122 | 9,365 | 5,625 | 331 |
| 0.70 | 4,044 | 9,086 | 4,462 | 89 |
| 0.80 | 1,306 | 7,299 | 4,182 | 55 |
| 0.85 | 302 | 4,246 | 4,152 | 51 |
| 0.90 | 76 | 1,169 | 4,115 | 41 |

The high same-language train–valid counts at 0.90 are consistent with substantial near-duplicate risk beyond exact whole-dialogue equality, but score alone cannot confirm duplication. Lower thresholds increase sensitivity and potentially false-positive quarantines. Artifacts: `experiments/candidate_scoring_v1/{scoring_config.json,scores_0000.npz … scores_0046.npz,all_candidate_scores.csv,scoring_summary.csv}`.

---

# 23. Semantic Leakage Mitigation and Conversation Grouping

**Status: Conservative screening and quarantine completed**  
**Notebook evidence:** positions 90–94.

Both same-language and cross-language thresholds were provisionally set to 0.50. This applied the exploratory cross-language operating point to same-language pairs as an intentionally conservative policy; it was not a separately calibrated same-language threshold.

| Risk screen outcome | Count |
|---|---:|
| Total pairs at or above threshold | 37,609 |
| Train–evaluation risk pairs | 23,877 |
| Within-evaluation risk pairs | 13,732 |
| Unique training conversations quarantined | 11,334 |

For each train–evaluation edge, the training endpoint was placed in quarantine, preserving the original evaluation pool. Multiple risk pairs can point to one training dialogue. No original raw conversation was destroyed.

| Language | Before | Retained train | Quarantined | Retention |
|---|---:|---:|---:|---:|
| Arabic | 50,969 | 45,158 | 5,811 | 88.60% |
| English | 51,558 | 46,035 | 5,523 | 89.29% |
| **Total** | **102,527** | **91,193** | **11,334** | **88.94%** |

Within the evaluation pool, the risk pairs formed edges of an undirected graph. Union–Find with path compression and union by size produced connected components, making each component indivisible during splitting.

| Group statistic | Count |
|---|---:|
| Evaluation conversations | 18,429 |
| Connected components | 7,753 |
| Singleton groups | 101 |
| Multi-conversation groups | 7,652 |
| Largest component | 2,292 (12.44% of evaluation pool) |
| Second-largest component | 55 |

The large component is an important limitation: transitive links at a low threshold can connect topically similar or generic conversations without all members being true equivalents. Keeping the component intact avoids breaking detected edges but may distort the distribution of topics, dialogue lengths, and difficulty. The exclusion is a conservative risk-reduction decision rather than a count of confirmed leakage cases.

Artifacts in `experiments/leakage_mitigation_v1/`: `potential_leakage_pairs.csv`, `train_evaluation_risks.csv`, `provisional_quarantine.csv`, `provisional_train_manifest.csv`, `evaluation_group_manifest.csv`, `group_sizes.csv`, `leakage_mitigation_summary.csv`, `mitigation_config.json`.

---

# 24. Group-aware Train / Validation / Test Splitting

**Status: Completed and verified**  
**Notebook evidence:** positions 95–98.

Anees did not provide a separate official test split. The 91,193 retained original training records were preserved, while all 18,429 original-validation records were divided into development validation and held-out test partitions. Seed 42 shuffled group records before stable descending-size sorting. For each group, the algorithm considered assignment to each evaluation split, minimizing the summed squared relative deviations from half the English and Arabic totals. Entire groups were assigned together.

| Split | Arabic | English | Total | Share |
|---|---:|---:|---:|---:|
| Train | 45,158 | 46,035 | 91,193 | 83.19% |
| Validation | 4,583 | 4,632 | 9,215 | 8.41% |
| Test | 4,582 | 4,632 | 9,214 | 8.40% |
| **Total** | **54,323** | **55,299** | **109,622** | **100%** |

The actual conversation proportions differ from the original proposed 80/10/10 because original-training preservation and semantic grouping took priority. Counts are language-version conversation records, not unique underlying bilingual dialogues.

Integrity assertions passed for disjoint conversation IDs across all three splits, evaluation group separation, no retained detected semantic-risk edge crossing splits, and quarantine separation. Remaining detected cross-split semantic-risk pairs: **0**. The check covers the retrieved, scored and thresholded pairs only; it does not demonstrate universal absence of semantic leakage. The final test data should not be used for vocabulary fitting, hyperparameter selection or checkpoint selection.

Artifacts: `experiments/final_splitting_v1/{final_split_manifest.csv,train_manifest.csv,validation_manifest.csv,test_manifest.csv,split_summary.csv,split_config.json}`. The split configuration was initially provisional pending final checks and licensing; subsequent sample verification and freeze passed. Permission was pending at this milestone and later reported obtained (Section 36).

---

# 25. Context–Response Extraction and Sample Deduplication

**Status: Completed**  
**Notebook evidence:** positions 99–102.

The full conversation text was restored by stable `conversation_id`, and all selected IDs were checked against `dataset_v1`. For a conversation with n turns, n−1 prospective samples are produced. At target position t (zero-based, starting at 1), the input window consists of turns `max(0,t−3):t`. The latest turn becomes `input`; the preceding zero to two turns become `context`; turn t becomes `response`. Thus the maximum history is **three preceding turns including the current input**, not three history turns plus another input. No future turn enters the context. The target is same-language by dataset provenance, not by a guarantee of perfect language identification.

## 25.1 Shared schema

| Field | Type | Meaning |
|---|---|---|
| sample_id | string | Conversation ID plus zero-based target turn index |
| conversation_id | string | Stable source conversation identifier |
| language | string | `ar` or `en` |
| split | string | `train`, `validation` or `test` |
| context | array of strings | 0–2 earlier utterances in chronological order |
| input | string | Immediately preceding utterance |
| response | string | Target next utterance |
| target_turn_index | integer | Zero-based target position in the conversation |

Illustrative record (not a claim that this exact row occurs in the data):

```json
{"sample_id":"en_train_100_turn_3","conversation_id":"en_train_100","language":"en","split":"train","context":["Hello, how are you?","I'm fine, thank you."],"input":"What are you doing today?","response":"I'm studying for my exam.","target_turn_index":3}
```

The extraction smoke test generated examples in both languages and asserted the expected n−1 count for each selected source dialogue. All three architectures will receive the same underlying context/input/target data; their tokenizers may differ. A common serialization convention and truncation policy should be coordinated before comparative experiments.

## 25.2 Sample fingerprint and deduplication policy

The fingerprint is SHA-256 over a compact UTF-8 JSON payload of `[language, normalized_context_list, normalized_input, normalized_response]`. Each text field is NFC-normalized, case-folded and whitespace-normalized. Original text, punctuation and context ordering are preserved in the exported sample. The fingerprint deliberately excludes IDs and split so identical normalized examples from different conversations can be detected. It includes the language and therefore does not detect translated sample equivalence.

The processing order was test → validation → train, with stable conversation-ID sorting within each split. The first occurrence of a fingerprint is kept; subsequent occurrences are counted as within-split or cross-split duplicates. Test has priority, then validation, then train. Files were written as UTF-8 JSONL with temporary-file replacement. This protects held-out examples but can change per-split size and natural repetition frequencies. Different valid responses for the same input/context are not removed unless the response is also identical.

| Split | Language | Raw samples | Within-split removed | Cross-split removed | Retained |
|---|---|---:|---:|---:|---:|
| Test | AR | 37,557 | 123 | 0 | 37,434 |
| Test | EN | 38,093 | 100 | 0 | 37,993 |
| Validation | AR | 33,610 | 16 | 27 | 33,567 |
| Validation | EN | 34,154 | 4 | 7 | 34,143 |
| Train | AR | 356,858 | 84,697 | 740 | 271,421 |
| Train | EN | 363,592 | 85,964 | 301 | 277,327 |
| **Total** | | **863,864** | **170,904** | **1,075** | **691,885** |

Total removed: 171,979 (19.91%); retained: 80.09%. The substantial within-training duplication reflects repeated normalized sample triples, not necessarily repeated entire dialogues. Conversation counts above describe the retained manifest; after sample deduplication, the number of conversations contributing at least one exported sample was not separately measured.

---

# 26. Final Dataset Verification and Version Freeze

**Status: Technical verification PASS; v1.0 frozen**  
**Notebook evidence:** positions 103–104.

The final verification re-read all three saved JSONL files, checked split and language metadata against the conversation manifest, checked context type/length/nonempty turns and nonempty input/response, asserted unique sample IDs and fingerprints across all files, and reconciled the total against the extraction summary. The saved outputs reported 691,885 unique IDs, 691,885 unique fingerprints and zero exact sample leakage by this fingerprint definition. This is a file-read verification in the student's notebook; the JSONL files themselves were not supplied for an independent audit in this documentation review.

| Split | Arabic | English | Total | Share |
|---|---:|---:|---:|---:|
| Train | 271,421 | 277,327 | 548,748 | 79.31% |
| Validation | 33,567 | 34,143 | 67,710 | 9.79% |
| Test | 37,434 | 37,993 | 75,427 | 10.90% |
| **Total** | **342,422** | **349,463** | **691,885** | **100%** |

Arabic comprises approximately 49.49% and English 50.51% of the final samples. The sample distribution is approximately 80/10/10 despite different conversation-level proportions.

| Verification | Result |
|---|---|
| Conversation ID separation | PASS |
| Conversation group separation | PASS |
| Detected semantic risk-pair separation | PASS (0 crossing edges) |
| Quarantine separation | PASS |
| Sample ID uniqueness | PASS |
| Exact normalized context–input–response fingerprint uniqueness | PASS (0 duplicates) |
| Conversation split consistency | PASS |
| Context window validation | PASS |
| Language metadata consistency | PASS |
| Empty input/response check | PASS |
| Final dataset verification | PASS |

## 26.1 Frozen dataset metadata

The final cell wrote `dataset_metadata.json` and printed `DATASET V1 FROZEN SUCCESSFULLY!`. Recorded version: 1.0; timestamp: `2026-12-06T20:57:19.600229+00:00`; seed 42; maximum context turns 3; technical verification PASS; license status `pending_confirmation` at the original freeze (later updated to `permission_obtained`; see Section 36). The final notebook reports these hashes and sizes (sizes calculated in MiB, despite the `size_mb` key):

| File | Samples | Size (MiB) |
|---|---:|---:|
| train.jsonl | 548,748 | 234.49 |
| validation.jsonl | 67,710 | 29.13 |
| test.jsonl | 75,427 | 31.75 |
| **Total** | **691,885** | **295.37** |

```text
train.jsonl
1c4962dd44f288fea9c0fad81ed81eb9f732e7b69a3b21d469ac1613b269ade7
validation.jsonl
20fb3a3803f7ffde51c6666ca7d88cc2a2c1ace2795328cb1c97490b5b0601fb
test.jsonl
2f109e8b29174c138241497c4ed0f0fc87df2ff4e1d86ff29dc32f2cd34562f2
```

These are hashes recorded by the saved notebook, not hashes independently recomputed from the unavailable JSONL files here. Before use, each model owner should verify file bytes against the metadata. A mismatch requires investigation and an explicitly versioned replacement, not silent editing.

## 26.2 End-to-end quantitative lineage

```text
123,796 raw conversation records
  - 30 invalid records
  - 1,628 normalized within-split duplicates
  - 456 exact train/valid overlaps
= 121,682 initially cleaned records
  - 702 strong heuristic quarantines
  - 24 additional AI-assisted poor-quality quarantines
= 120,956 quality-filtered records
  - 11,334 training semantic-risk quarantines
= 109,622 final split-manifest records
  → 863,864 prospective context–response samples
  - 170,904 within-split sample duplicates
  - 1,075 cross-split sample duplicates
= 691,885 unique exported samples
```

Conversation counts and sample counts are different units. Approximately 88.55% of raw conversation records remain in the final manifest. No dialogue model accuracy, loss, perplexity or generation quality is implied by preprocessing success.

---

# 27. Persistent Artifact Inventory and Reproduction Guide

**Status: Dataset artifacts produced and handover verification passed; actual team receipt pending**

```text
Multilingual_Dialogue_Generation/  (Google Drive project root)
├── experiments/
│   ├── semantic_calibration/
│   ├── dataset_quality_audit/
│   ├── quality_filtering/
│   ├── candidate_retrieval_v1/
│   ├── candidate_scoring_v1/
│   ├── leakage_mitigation_v1/
│   └── final_splitting_v1/
├── embeddings/full_dataset_v1/
│   ├── config.json
│   └── shard_0000.npz … shard_0236.npz
└── data/processed/anees_v1/
    ├── train.jsonl
    ├── validation.jsonl
    ├── test.jsonl
    ├── extraction_summary.csv
    ├── final_sample_summary.csv
    └── dataset_metadata.json
```

All paths above correspond to code and recorded notebook results. The raw repository resides at `/content/anees` during the Colab session; it is not guaranteed to persist after a runtime reset. The initial local repository structure described in Section 3 is separate from the cloud artifacts.

| Notebook positions | Stage | Principal evidence |
|---|---|---|
| 1–24 | Environment, load, EDA, cleaning, alignment, sanity test | Cleaning and cosine outputs |
| 25–36 | Prefix calibration | 70 pairs and threshold metrics |
| 37–53 | Ordered DP and additional evaluation | 70/120-pair results and plots |
| 54–55 | Runtime recovery | Reproduced clean counts and restored experiments |
| 56–69 | Quality audit and filtering | 120,956-record manifest |
| 70–78 | GPU and full embeddings | 237 saved shards |
| 79–82 | Verification and retrieval | 928,854 canonical pairs |
| 83–89 | Candidate scoring | 47 chunks and threshold summary |
| 90–94 | Risk quarantine and grouping | 11,334 quarantine IDs, 7,753 evaluation groups |
| 95–98 | Final splitting | 109,622 records, split integrity PASS |
| 99–103 | Extraction and verification | 691,885 samples, verification PASS |
| 104 | Version freeze | Metadata and SHA-256 hashes |

For use of the frozen data, mounting Drive and verifying metadata/file hashes is sufficient; the embedding and scoring pipeline is not a training-time dependency. For full regeneration, pin the raw repository commit, embedding model revision, exact library versions, seeds, data manifests and reviewed label identities; restore or regenerate stages in dependency order. The existing notebook uses `git clone --depth 1` without recording a pinned commit. This and the mixed historical runtime outputs are reproducibility limitations, not evidence that the current frozen files are invalid.

---

# 28. Dataset Limitations, Licensing and Team Handover

## 28.1 Limitations and responsible interpretation

- Machine-translated Arabic can be unnatural, semantically inaccurate or incoherent; it is not a curated Egyptian Arabic dialogue corpus. AI-assisted ordinal ratings were exploratory and do not establish human translation quality.
- Calibration labels were assigned via pair IDs and predictions were visible; two CSV versions differ in candidate identity. The apparent perfect DP results are not reliable evidence of unbiased generalization. Human review with stable keys and blinded scores is recommended.
- Top-k retrieval is not exhaustive; no full-corpus recall estimate or independent same-language threshold calibration was performed. Risk quarantine and connected-component grouping can remove or group nonduplicate content.
- The largest group (2,292) and test-first deduplication can alter topical, length and difficulty distributions. Further length-distribution and per-source analysis are useful if time and provenance permit; the exact source dataset of each record was not retained in the current sample schema.
- Exact sample fingerprints preserve the full selected text tuple and language; they do not detect partial-context leakage, translated samples, paraphrases, or semantic overlaps missed by retrieval.
- The file checks validate metadata and nonempty content, not semantic correctness, safe content, or actual same-language response quality for every record. Personal information, offensive content and residual bias have not been exhaustively audited.
- Pretrained model contamination cannot be ruled out merely by splitting the fine-tuning data. The test set must remain excluded from tuning and vocabulary fitting.

## 28.2 Licensing — historical concern and current permission scope

The Anees repository aggregates DailyDialog, EmpatheticDialogues, PersonaChat and BlendedSkillTalk and includes machine-translated Arabic derivatives. At the original freeze, the available documentation did not establish a clear license for all aggregated/translated content. Hana subsequently reported obtaining permission directly from dataset owners for academic project use, model training and sharing with the project team. The metadata has been updated accordingly (Section 36). The underlying correspondence has not been provided for independent verification, and public redistribution remains unconfirmed. Preserve the permission evidence and source attributions; do not represent the dataset as unrestricted or openly licensed on the basis of this internal permission. The scope of third-party source rights has not been independently audited.

## 28.3 Handover contract

Provide the three JSONL files, updated metadata and hashes, final summary and extraction summary as the six-file release, together with the existing dataset README and the fixed test generation benchmark described in Sections 46–47. Provide this documentation separately and frozen conversation manifests where appropriate. Internal sharing is now permitted according to Hana; see Section 36. The intended recipients are Hana (Seq2Seq), Sadek (scratch Transformer), Toqa (pretrained Transformer), Zenab (evaluation coordination), and Basmala (integration). Handover verification has passed; actual sharing and receipt are not confirmed.

All owners should use the same split files and example identities; any computationally necessary training subset should be fixed and documented consistently. Tokenizers can differ by architecture, but the dialogue history, target response, evaluation protocol, test examples, and language breakdown should be comparable. Fit trainable vocabulary/tokenizer statistics using training data only; use validation for hyperparameter selection and test for final evaluation. Agree on input serialization and metrics before experiments. The dataset pipeline is not itself one of the three required dialogue-generation models.

---

# 29. Phase 2 — Seq2Seq Pilot Setup and Colab Account Transition

**Status: Completed**  
**Evidence:** `03_seq2seq_lstm_attention (2).ipynb`, physical cells 1–4; account transition described by Hana.

## 29.1 Model development objective

The traditional baseline is a neural encoder–decoder trained from randomly initialized parameters, not a pretrained dialogue model or a response lookup system. It uses one shared multilingual vocabulary, an explicit source language marker, up to two preceding utterances plus the current message, a bidirectional recurrent encoder and a unidirectional recurrent decoder. It predicts the next response in the input language. The embedding model used in the earlier semantic leakage pipeline is not used as a dialogue-generation component.

The first objective was to demonstrate end-to-end trainability of the frozen dataset with limited computational cost, not to establish final conversational quality. The subsequent objective is to improve relevance and diversity while retaining the same held-out splits. The notebook created for this phase is `03_seq2seq_lstm_attention.ipynb` (the saved upload carries the suffix `(2)`).

## 29.2 Google Drive account transition

Hana reported reaching the GPU usage limit on the original Google account. The project folder was shared with a second account with editing permission; a shortcut in that account's My Drive provided access to the existing project root. The workflow retained one shared dataset rather than downloading or regenerating data. The new notebook mounted Drive and verified the existing paths:

```text
/content/drive/MyDrive/Multilingual_Dialogue_Generation/
    data/processed/anees_v1/
    models/seq2seq/
    checkpoints/seq2seq/
    experiments/seq2seq/
```

The output listed all six dataset files and returned `Project Exists: True` and `Dataset Exists: True`. The training artifacts actually written by the pilot were stored under `experiments/seq2seq/pilot_v1/`; creation of the model/checkpoint directories does not establish that they contain a deployment package.

| Runtime component | Recorded result |
|---|---|
| PyTorch | 2.14.1+cu130 |
| PyTorch CUDA build | 13.0 |
| CUDA available | True |
| GPU | Tesla T4 |
| GPU memory | 14.56 GiB (as printed by PyTorch) |
| GPU computation | PASS (1,000 × 1,000 random matrix multiplication) |
| Shared Drive write permission | PASS (temporary test file) |
| Seed | 42 (Python, NumPy, PyTorch CPU/CUDA) |

The temporary file test verified write access at the time of the run. CUDA seeds improve reproducibility but do not guarantee bitwise deterministic training. Colab allocation remains variable.

## 29.3 Frozen dataset integrity on the new account

Cell 4 streamed each JSONL file in 1 MiB blocks through SHA-256, compared the resulting digest to the hard-coded original freeze values in Section 26.1, and asserted file existence. All three hashes matched. The displayed counts were expected counts from the frozen configuration, not a fresh row count in this cell. The previous dataset-generation notebook had already verified actual row counts and sample identities. No data regeneration, new split or raw embedding recomputation was needed.

| Split | Expected samples | Hash check |
|---|---:|---|
| Train | 548,748 | PASS |
| Validation | 67,710 | PASS |
| Test | 75,427 | PASS |
| **Total** | **691,885** | **PASS** |

Reading the test file bytes for integrity is not model evaluation or test-based tuning. The pilot does not parse its text for training, vocabulary fitting or generation evaluation.

---

# 30. Balanced Pilot Dataset Preparation

**Status: Completed**  
**Evidence:** cells 5–8.

## 30.1 Sampling design

The pilot uses fixed-size stratified reservoir sampling to avoid loading the complete JSONL files into RAM. Each language has its own reservoir and count. The first k samples of a language fill its reservoir; for the n-th later sample, a uniform random integer j in [0,n-1] determines whether to replace an existing entry (j < k). The two reservoirs are combined and shuffled. `random.Random(42)` is initialized separately for each split. The input file order and sampling seed determine the selected samples.

| Split | Arabic | English | Total | Fraction of full split |
|---|---:|---:|---:|---:|
| Pilot train | 10,000 | 10,000 | 20,000 | 3.65% |
| Pilot validation | 1,000 | 1,000 | 2,000 | 2.95% |
| **Total** | **11,000** | **11,000** | **22,000** | — |

Sampling is uniform at the sample level within language, not at the conversation or topic level. Multiple turns of one conversation may appear in a reservoir, and longer conversations may contribute more examples. Balance here means sample-count balance, not equal token counts, quality or domain distribution.

## 30.2 Separation and traceability checks

- Exact language counts were asserted for both reservoirs.
- All 20,000 training and 2,000 validation sample IDs were unique within their respective subsets.
- The training and validation sample-ID sets were disjoint.
- The training and validation conversation-ID sets were disjoint.
- The chosen sample IDs, conversation IDs and language values were written to `pilot_v1/train_manifest.csv` and `pilot_v1/validation_manifest.csv`.

All recorded assertions passed. These checks inherit the dataset's conservative semantic-risk screening; they do not establish exhaustive semantic independence.

## 30.3 Qualitative inspection of six pilot training examples

Cell 6 printed three English and three Arabic samples with their IDs, preceding context, input and target. Observed examples included:

| Sample ID | Observed topic or issue |
|---|---|
| en_train_50333_turn_9 | Workplace and social advice; contextually connected target |
| en_train_34635_turn_2 | Family conversation; awkward wording and possible inconsistent details |
| en_train_31415_turn_5 | Halloween costumes; relevant follow-up question |
| ar_train_34894_turn_11 | Pets; malformed name/breed wording |
| ar_train_49670_turn_6 | Gaming and naval work; literal phrase `هل تعزف على الكمبيوتر على الإطلاق؟` |
| ar_train_15354_turn_5 | Cooking; understandable target despite awkward previous translation |

These six examples reinforce the known translation and coherence limitations. They were inspected for format and usability rather than formally labeled. No further sample deletion or dataset modification was made for this pilot. The Tokenizers library was installed and verified as version 0.23.3.

---

# 31. Multilingual Byte-Level BPE Tokenization

**Status: Implemented and verified on six bilingual examples**  
**Evidence:** cells 9–13.

## 31.1 Tokenizer design and fitting

A new shared byte-level Byte Pair Encoding (BPE) tokenizer was trained using Hugging Face `tokenizers`, rather than loading a pretrained tokenizer. BPE repeatedly merges frequent adjacent symbols into reusable subword units. Byte-level encoding represents the UTF-8 bytes of text and can represent rare words and both writing systems using its initial alphabet. This is useful for Arabic morphological variation and English spelling variation. It does not correct mistranslations or enforce semantic understanding.

| Setting | Value |
|---|---|
| Model | BPE, `unk_token="<unk>"` |
| Pretokenizer | ByteLevel, `add_prefix_space=False` |
| Decoder | ByteLevel |
| Initial alphabet | ByteLevel.alphabet() |
| Requested / achieved vocabulary | 8,000 / 8,000 |
| Minimum merge frequency | 2 |
| Fitting corpus | Context turns, input and response of the 20,000 training samples only |
| Saved artifact | `pilot_v1/tokenizer.json` |

The iterator yields each turn independently. Repeated utterances may contribute multiple times to merge frequencies. The validation and test texts were not used for tokenizer fitting. Word-level and Unigram alternatives were considered in planning, but no empirical comparison against them was run. The 8,000-token vocabulary is a baseline choice, not an experimentally optimized result.

## 31.2 Special tokens and stable IDs

| Token | ID | Purpose |
|---|---:|---|
| `<pad>` | 0 | Batch padding, ignored by loss |
| `<unk>` | 1 | Unknown token fallback |
| `<bos>` | 2 | Decoder start |
| `<eos>` | 3 | End of source/response |
| `<ar>` | 4 | Arabic source language indicator |
| `<en>` | 5 | English source language indicator |
| `<sep>` | 6 | Utterance separator |

The language token conditions the model on the requested language but does not mathematically prevent other-language output. These IDs must remain consistent with the embedding and output projection of any checkpoint using this tokenizer.

## 31.3 Round-trip verification

Six bilingual strings were encoded and decoded; equality with the original string and absence of `<unk>` were asserted. All six passed. Examples of actual token IDs:

| Text | IDs |
|---|---|
| Hello, how are you today? | 1217, 18, 849, 431, 312, 1010, 37 |
| I enjoy reading books. | 47, 1027, 2250, 2237, 20 |
| مرحبا، كيف حالك اليوم؟ | 868, 296, 804, 983, 795, 329 |
| أنا أحب قراءة الكتب. | 405, 521, 4385, 2803, 20 |

Byte-level token strings can look like mojibake when displayed directly; their decoded text is the meaningful representation. The six examples are a smoke test, not an exhaustive corpus-wide round-trip test.

## 31.4 Sequence-length analysis

Source length counts the context and input token IDs plus turn separators, language marker and EOS. Target length counts the response IDs plus BOS and EOS. The statistics below are the saved outputs for the 20,000 pilot training samples before truncation.

| Statistic | EN source | EN target | AR source | AR target |
|---|---:|---:|---:|---:|
| Count | 10,000 | 10,000 | 10,000 | 10,000 |
| Mean | 46.21 | 18.43 | 42.42 | 16.91 |
| Standard deviation | 22.72 | 9.69 | 23.01 | 9.66 |
| Minimum | 4 | 4 | 4 | 3 |
| Median | 44 | 17 | 40 | 15 |
| 90th percentile | 74 | 30 | 68 | 28 |
| 95th percentile | 86 | 36 | 80.05 | 34 |
| 99th percentile | 118 | 50 | 108.01 | 52 |
| Maximum | 258 | 132 | 578 | 128 |

The lengths 96 source and 48 target were retained after comparing them with the measured distributions. They cover most samples and limit memory usage in the additive attention and vocabulary-logit tensors.

| Language | Source exceeds 96 | Source fits | Target exceeds 48 | Target fits |
|---|---:|---:|---:|---:|
| English | 264 (2.64%) | 97.36% | 125 (1.25%) | 98.75% |
| Arabic | 199 (1.99%) | 98.01% | 127 (1.27%) | 98.73% |
| Total | 463 (2.315%) | 97.685% | 252 (1.26%) | 98.74% |

The source and target exceedance counts must not be added to claim the number of distinct truncated examples, because they can overlap. Statistics apply to the pilot train subset, not the full dataset or validation. The model-specific caps do not modify frozen JSONL text.

Saved artifacts: `token_length_analysis.csv`, `token_length_distribution.png`, `truncation_analysis.csv`. The histogram plots visualize English/Arabic source and target token distributions. Re-evaluate the caps at larger training scale and report actual tokenization/truncation effects on validation and test at final evaluation.

---

# 32. PyTorch Dataset, Source Serialization and Dynamic Padding

**Status: Implemented; DataLoader smoke test PASS**  
**Evidence:** cell 14.

## 32.1 Input and target construction

Each JSONL sample is serialized as a same-language sequence:

```text
Source: [language ID] context_1 [SEP] context_2 [SEP] input [EOS]
Target: [BOS] response [EOS]
```

Only available context turns are inserted (0–2). The same `encode_source()` is reused at inference. Source content is truncated from the left to keep the newest content within 94 IDs, with two reserved positions for language and EOS. Target content is truncated from the right to keep the first 46 IDs, with BOS/EOS reserved. `truncate_ids()` attempts to avoid incomplete UTF-8 boundary characters by dropping leading/trailing IDs if decoded truncated text starts/ends with U+FFFD. This is a boundary heuristic, not a comprehensive Unicode or reserved-token audit. Very long current messages can still be partially lost, and appending EOS after target truncation may teach an artificial stopping point. Future audits should check special-token literals in raw text and decoded boundaries over the full dataset.

## 32.2 Data representation and batching

`DialogueDataset` eagerly converts each sample to a pair of variable-length `torch.long` tensors. `collate_fn()` collects source lengths before padding and pads source/target to the maximum sequence length in the current batch with ID 0. Source lengths remain on CPU for `pack_padded_sequence`. The training loader shuffles using a seeded `torch.Generator`; validation does not shuffle. Both use pinned memory. No vocabulary fitting is performed here.

| Parameter / check | Recorded result |
|---|---|
| Batch size | 32 |
| Train batches | 625 |
| Validation batches | 63 (last batch contains 16 samples) |
| Source shape in loader smoke test | (32, 86) |
| Target shape in loader smoke test | (32, 44) |
| Lengths shape | (32,) |
| Source / target cap assertions | PASS |
| Non-padding source count equals source length | PASS |

The batches are padded independently, so later batches can have different widths. The eager representation is appropriate for the pilot but may consume substantial host memory at 548,748 samples; consider cached compact token arrays or lazy dataset access before full training. The smoke checks are batch-level, not exhaustive assertions across every future batch.

---

# 33. Seq2Seq LSTM with Additive Attention — Implemented Architecture

**Status: Implemented from randomly initialized PyTorch layers; architecture verification PASS**  
**Evidence:** cells 15–16.

## 33.1 Architecture and parameterization

```text
Source token IDs + true lengths
  → shared trainable embedding (128)
  → packed bidirectional LSTM encoder (128 per direction)
      ├─ per-position encoder outputs (256) ───────────────┐
      └─ final forward/backward hidden and cell states     │
          → concatenate + separate linear/tanh bridges     │
          → decoder initial hidden and cell (256)          │
Shifted target IDs → shared embedding → LSTM decoder (256) │
                                            ↓              ↓
                                      additive attention over source
                                            ↓
                      concatenate decoder state + context (512)
                                            ↓
                                   linear output (8,000 logits)
```

The decoder uses full teacher forcing during training. Attention is computed **after** producing decoder states, rather than feeding attention context into the decoder's recurrent state update as in the original Bahdanau formulation. This Bahdanau-style additive scoring variant allows vectorized teacher-forced decoding across target time steps. The recurrent layers are PyTorch `nn.LSTM`, which is appropriate for the traditional model; the separate scratch-Transformer restrictions apply to the other architecture.

| Layer | Configuration | Parameters (derived) |
|---|---|---:|
| Shared embedding | 8,000 × 128 | 1,024,000 |
| Encoder | single-layer BiLSTM, input 128, hidden 128/direction | 264,192 |
| Decoder | single-layer LSTM, input 128, hidden 256 | 395,264 |
| Hidden bridge | 256 → 256 with bias | 65,792 |
| Cell bridge | 256 → 256 with bias | 65,792 |
| Encoder attention projection | 256 → 128 with bias | 32,896 |
| Decoder attention projection | 256 → 128 with bias | 32,896 |
| Attention scorer | 128 → 1 without bias | 128 |
| Output projection | 512 → 8,000 with bias | 4,104,000 |
| **Total trainable** | **All parameters trainable** | **5,984,960** |

Dropout probability 0.2 is applied to embeddings and the combined decoder/context output before the vocabulary projection. There is no explicit multi-layer LSTM internal dropout because each LSTM has one layer. The output projection is not weight-tied to the shared embedding. The output layer accounts for approximately 68.57% of parameters.

## 33.2 Tensor flow and attention equations

Let B = batch size, S = padded source length, T = shifted target length, V = vocabulary size. The main shapes are:

| Tensor | Shape |
|---|---|
| Source IDs | (B, S) |
| Source embedding | (B, S, 128) |
| Encoder outputs H | (B, S, 256) |
| Encoder final hidden / cell before concatenation | (2, B, 128) each |
| Bridged decoder hidden / cell | (1, B, 256) each |
| Decoder outputs D | (B, T, 256) |
| Attention projected sum | (B, T, S, 128) |
| Scores and normalized weights | (B, T, S) |
| Attention context | (B, T, 256) |
| Decoder/context concatenation | (B, T, 512) |
| Output logits | (B, T, 8,000) |

For source position i and decoder step t, the learned score is:

```text
e[t,i] = v^T tanh(W_enc H[i] + b_enc + W_dec D[t] + b_dec)
alpha[t,i] = softmax_i(masked e[t,i])
c[t] = sum_i alpha[t,i] H[i]
logits[t] = W_out dropout(concat(D[t], c[t])) + b_out
```

The source padding mask sets scores at PAD positions to negative infinity before the source-axis softmax. Thus normalized attention weights over real source tokens sum to one and padding positions contribute zero. Packing the encoder avoids treating right-padding as actual recurrent input. The model consumes logits directly in cross-entropy without manually applying output softmax during training.

## 33.3 Forward/backward and attention verification

| Test | Recorded result |
|---|---|
| Total / trainable parameters | 5,984,960 / 5,984,960 |
| Model device | cuda:0 |
| Logits shape | (32, 44, 8,000) |
| Labels shape | (32, 44) |
| Initial loss | 8.987038612365723 |
| Forward pass | PASS |
| Backward pass | PASS |
| All trainable gradients exist and are finite | PASS |
| Attention sum equals one (tolerance 1e-5) | PASS |
| Attention weights on PAD positions equal zero | PASS |

The initial loss is close to ln(8000) ≈ 8.9872, consistent with near-uniform initial predictions. The smoke test clears gradients without an optimizer update. These checks demonstrate a functioning computational graph and mask for the tested batch, not proof of model generalization or convergence.

---

# 34. Pilot v1 — Actual Training, Validation and Checkpointing

**Status: Completed, 3 epochs**  
**Evidence:** cells 17–18.

## 34.1 Frozen pilot configuration

| Setting | Value |
|---|---|
| Dataset | Anees v1.0 |
| Experiment | `pilot_v1` |
| Train / validation | 20,000 / 2,000 balanced samples |
| Seed | 42 |
| Vocabulary | 8,000 |
| Embedding | 128 |
| Encoder / decoder hidden | 128 per direction / 256 |
| Attention dimension | 128 |
| Source / target cap | 96 / 48 |
| Batch size | 32 |
| Dropout | 0.2 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Teacher forcing | 1.0 |
| Gradient clipping | global norm 1.0 |
| Epochs | 3 fixed |
| Best model criterion | minimum validation token cross-entropy |
| Early stopping / scheduler | not implemented in this pilot |
| Mixed precision | not explicitly used |

## 34.2 Training and metric calculation

The decoder input is `tgt[:, :-1]` and the label is `tgt[:, 1:]`. Thus BOS is supplied as the first input, and the model predicts the response and EOS. During training, the true preceding target IDs are available (100% teacher forcing). Validation also uses teacher forcing for comparable token likelihood, but dropout is disabled and gradients are not tracked. Autoregressive generation is evaluated separately in Section 35.

For valid non-padding target positions, the cross-entropy is the negative log probability assigned to the reference token. Per-batch loss is the sum over valid positions divided by their count; after backpropagation, gradients are clipped to norm 1.0 and Adam updates parameters. Epoch metrics sum token losses and valid-token counts across batches, rather than averaging batch means equally. The language-specific metrics select rows by the first source token (`EN_ID` or `AR_ID`). Perplexity is `exp(mean token cross-entropy)`.

The overall loss is token-weighted, not the unweighted mean of Arabic and English losses. Perplexity depends on tokenizer segmentation and should not be compared directly across different vocabulary/tokenizer systems without qualification. It measures reference-token prediction, not standalone response relevance or correctness.

## 34.3 Actual recorded training results

| Epoch | Train loss | Validation loss | Validation PPL | EN val loss | AR val loss | EN PPL | AR PPL | Seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6.0068 | 5.3708 | 215.0305 | 5.0400 | 5.7427 | 154.4677 | 311.9137 | 21.2500 |
| 2 | 5.1559 | 5.0007 | 148.5143 | 4.7203 | 5.3160 | 112.1980 | 203.5642 | 20.9487 |
| 3 | 4.7647 | 4.8301 | 125.2253 | 4.5742 | 5.1179 | 96.9512 | 166.9771 | 21.6127 |

Total measured epoch train/validation duration: 63.8114 s (approximately 1 min 4 s), excluding setup, tokenizer fitting, preprocessing, plotting, inference and checkpoint writes after the timing measurement. Average: 21.27 s/epoch. A total of 1,875 training batches were processed over three epochs. All three epochs saved a new best model and the latest checkpoint.

Derived from displayed rounded metrics:

- Training loss decreased by 1.2421 (20.68%) between epochs 1 and 3.
- Validation loss decreased by 0.5407 (10.07%).
- Validation perplexity decreased by 89.8052 (41.76%).
- English validation loss decreased by 0.4658 (9.24%); Arabic by 0.6248 (10.88%).
- At epoch 3, Arabic validation loss is 0.5437 above English and Arabic token perplexity is approximately 1.72 times English token perplexity.

The decreasing train/validation losses establish learning on the selected examples. The final validation loss is slightly above training loss, and the validation curve does not turn upward during the observed three epochs. No clear overfitting trend is visible yet; this does not rule out future overfitting. The Arabic/English gap may reflect translation quality, segmentation, lexical variation, sample difficulty or architecture. The experiment does not isolate a causal contribution from any one factor.

## 34.4 Persistence and plots

| Artifact (under `experiments/seq2seq/pilot_v1/`) | Content |
|---|---|
| `model_config.json` | Hyperparameters, seed, sample counts, version |
| `best_model.pt` | Model state_dict at lowest validation loss (epoch 3) |
| `last_checkpoint.pt` | Epoch, model/optimizer state, best loss, history, config |
| `training_history.csv` | Losses, language metrics, perplexity, epoch times |
| `pilot_training_curves.png` | Train/validation loss, language-specific val loss and perplexity |

The notebook printed successful save messages after each epoch, and cell 19 successfully loaded `best_model.pt` for inference. The checkpoint files and CSV have not been independently inspected outside the notebook. The pilot checkpoint does not record RNG state or implement an automatic resume routine, so exact interrupted-training continuation is not established. Scale and Full v1 subsequently added checkpoint-resume state (Sections 37 and 39); deliberate restart-equivalence testing remains outstanding. The tokenizer, model code and configuration are required to reconstruct the state_dict; a weights file alone is not a standalone chatbot.

---

# 35. Autoregressive Generation and Initial Error Analysis

**Status: Initial greedy generation completed; final model quality not yet established**  
**Evidence:** cells 19–20.

## 35.1 Inference procedure

The best checkpoint is loaded with `weights_only=True` and the model set to evaluation mode. `generate_response()` checks the language (`en` or `ar`), serializes the current message and latest two preceding turns, encodes the source once, and initializes the decoder with bridged states. Starting with BOS, each iteration embeds the previously selected token, updates the LSTM state, computes masked additive attention, obtains vocabulary logits and selects `argmax`. PAD, UNK, BOS, AR, EN and SEP are blocked from output. EOS terminates generation; otherwise the loop is bounded by `MAX_TGT_LEN - 1 = 47` iterations. The selected IDs are decoded back into text. No reference response is provided during generation.

This is greedy decoding: no beam search, sampling, repetition penalty, language-constrained vocabulary, or minimum length. Although the language condition is supplied, it is not a strict output-language guarantee. Byte-level generation can also end on an incomplete character; corpus-level decoding validity remains to be checked.

## 35.2 Eight custom prompt results (actual saved outputs)

| Language | Input | Generated response | Preliminary interpretation |
|---|---|---|---|
| EN | Hello, how are you? | I am doing well. How about you? | Relevant and natural greeting |
| EN | What is your favorite hobby? | I'm a good idea. | Inappropriate generic response |
| EN | I feel sad today. | I am sorry. How about you? | Partial empathy; awkward follow-up |
| EN | Do you like watching movies? | I am a good idea. | Irrelevant response |
| AR | مرحبا، كيف حالك؟ | أنا أبلي بلاءً حسناً حسناً | Relevant but repeats a word |
| AR | ما هي هوايتك المفضلة؟ | لا، أنا أبلي بلاءً حسناً | Does not answer the question |
| AR | أشعر بالحزن اليوم. | هل أنت بخير؟ | Appropriate follow-up |
| AR | هل تحب مشاهدة الأفلام؟ | أنا أبلي بلاءً حسناً | Generic, unrelated reply |

All eight outputs are visibly in the requested language. This is an informal observation of a small prompt set, not a population-level language-accuracy score. The qualitative interpretations are AI-assisted, not independently rated. Greeting and empathy prompts worked better than open-ended preference questions in these examples.

## 35.3 Validation generation evidence

Cell 20 generated responses for the first ten English and ten Arabic examples in the seeded, shuffled validation reservoir. It preserved sample ID, language, context, input, reference and prediction in `pilot_generated_responses.csv` (UTF-8 with BOM). The following table retains the actual input, reference and prediction outputs for all 20 examples; complete contexts and sample IDs remain in the exported CSV and notebook. The examples are a development diagnostic, not a final test or human gold standard.

| # | Lang | Input | Reference | Generated |
|---:|---|---|---|---|
| 1 | en | I dont wont to have to gotrow that. Scars me. | It is very scary, But we cannot avoid death. | I am sure you can relate a lot of the time. |
| 2 | en | Hello, Steven. How do you get along with your job? | Actually, I learn many things from it. I find that I am a quick learner in new things. | I'm a good idea. |
| 3 | en | Smoking and drinking gives me severe headache. | I enjoy meat very much, Where does your dad work? | I'm sure you are a lot of the time. |
| 4 | en | Okay pudding makes me really gassy, Thanks! | My four sisters used to make me eat pudding. I hated it. | I am sure you are a lot of the time. |
| 5 | en | Hey, What's new? | Not much. Just sitting here eating some Chinese food. Is that the paper? Why don't you open it and tell me my horoscope? | I'm a good idea, I'm a good idea. |
| 6 | en | I am a teacher and a dancer, In London my mother was a ballet dancer who was famous so i took after her. | Oh very nice who was your mother if i may ask? | I am a lot of my favorite food. |
| 7 | en | It is pretty crazy how fast grow up when you get older, It seems like a couple of weeks and they are in high school. | Yeah but i dont see him very often maybe that is why i always get shocked when i see him. | I am sure you are a lot of the time. |
| 8 | en | Great! I'm in ny, But my father is still in china. Do you have pets? | I have 1 dog and 1 cat. How long have you been in ny? | I am a fan of my favorite. |
| 9 | en | That sounds like hard work. I hope you are paid well. | It pays decent and feeds the kids so I can't complain. | I am a lot of my favorite. |
| 10 | en | My fox terrier is also very hyper. | Do you have any plans today? | I am sure you can relate a lot of the time. |
| 11 | ar | حسناً، لا تتردد في سؤالي عن أي شيء وسأحاول أن أملأ التفاصيل | هل يمكنني أن أسأل أولاً عن حزمة المكافأة؟ | هذا رائع، أنا متأكد من ذلك، أنا متأكد من ذلك، لا أستطيع أن يكون هناك الكثير من ذلك. |
| 12 | ar | هذا يبدو رائعاً، يجب أن أنظر في الأمر قريباً | بالتأكيد، إنها طريقة مرحة للخروج من المنزل ومقابلة أناس آخرين! | هذا رائع، أنا متأكد من ذلك، أنا متأكد من ذلك، لا أستطيع أن يكون هناك الكثير من ذلك. |
| 13 | ar | مرحباً يا (بوب)، ماذا يمكنني أن أفعل لك؟ | هل من الممكن الانتقال إلى غرفة أخرى؟ | أنا لا أعرف، أنا فقط في الواقع، أنا فقط في الواقع، أنا فقط في الواقع، أنا فقط في الواقع، أنا فقط في الواقع، أنا فقط في الواقع، أنا فقط في الواقع، أنا فقط في الواقع، أنا فقط في |
| 14 | ar | هل السائقين يتحدثون الإنجليزية؟ | البعض أفضل من الآخرين لكن لا يجب أن يكون لديك مشكلة | لا، أنا فقط في الواقع، أنا فقط في الواقع، أنا فقط في الواقع، لكنّي لا أعرف، لكنّي لا أعرف، لكنّي لا أعرف، لكنّي لا أعرف، لكنّي لا أعرف، |
| 15 | ar | علاوة على ذلك، اشتريت أول منزل لي في (ديسمبر)! | كم هذا مثير، أنا أتمتع بالتسوق، أنا أملك منزل أحلامي بالفعل، أتطلع للحصول على سيارة أحلامي! | هذا رائع، أنا متأكد من ذلك، أنا متأكد من ذلك. |
| 16 | ar | نعم، يجب أن أنهض مبكراً للذهاب إلى العمل | حسناً، أحتاج إلى نموذج لإنهاء محفظة صوري | هذا رائع، هل كنت في أي شيء؟ |
| 17 | ar | لقد عملت بجد طوال الليل من أجل هذا الإمتحان يستغرق 5 أشهر لإستعادة النتائج والانتظار يقتلني | آمل أنكِ قمتِ بعمل جيد عليه | هذا رائع، هل كنت في أي شيء؟ |
| 18 | ar | نجاح باهر، كل ما فعلته هو لعب كرة القدم في الكلية. | (كول)، لقد علّمت بعض اللاعبين أن يكونوا معلمين في المدرسة الإبتدائية. | هذا يبدو رائعاً جداً |
| 19 | ar | أي شيء يحدث في التكرار يصبح قديماً بسرعة لا يهم أين أنت | أجل، وهذه هي مشكلة محطات الإذاعة! | هذا رائع، أنا متأكد من ذلك، أنا متأكد من ذلك. |
| 20 | ar | مرحباً كيف حالك اليوم؟ | أنا أقوم بالطعام، فقط أحظى براحة في العمل وظائف المكتب تصبح طبيعية قليلاً | أنا أبلي بلاءً حسناً، حسناً كيف حالك؟ |

## 35.4 Error categories and interpretation

- **Generic response collapse:** repeated high-frequency phrases such as `I'm a good idea.` and `هذا رائع، أنا متأكد من ذلك` appear across unrelated contexts. Exact repeated-string counts derived from the displayed predictions are reported below. The limited sample and greedy decoding favor frequent completions; they are not proof of a particular cause.
- **Repetition within responses:** Arabic outputs include repeated `أنا فقط في الواقع` and `لكنّي لا أعرف`; an English example repeats `I'm a good idea`. The bounded decoding loop prevents indefinite generation but does not eliminate repetition.
- **Contextual mismatch:** job, pet and movie prompts receive unrelated phrases. The model is not yet reliably answering the actual question.
- **Partial grammatical fluency:** some outputs are grammatical but not meaningful; others combine fragments awkwardly. The source dataset itself contains spelling, coherence and translation problems, including references that do not answer the input directly.
- **Exposure bias:** full teacher forcing trains on correct past target tokens, whereas inference conditions on its own predictions; mistakes can accumulate. This is a plausible contributor, not an experimentally isolated result.
- **Language conditioning:** all 20 displayed validation predictions appear in their requested language. This is qualitative evidence only; larger heuristic script-match evaluations were subsequently completed (Sections 38–46).

- Descriptive exact-string diversity for the ten EN validation outputs: 8 unique responses out of 10; 4 outputs belong to repeated-string groups; most frequent exact response occurs 2 times. These are small-sample diagnostics calculated from the saved predictions, not formal corpus-wide diversity metrics.
- Descriptive exact-string diversity for the ten AR validation outputs: 7 unique responses out of 10; 6 outputs belong to repeated-string groups; most frequent exact response occurs 2 times. These are small-sample diagnostics calculated from the saved predictions, not formal corpus-wide diversity metrics.


The first pilot used only 3.65% of the available training examples and three epochs. It verifies training feasibility, not production readiness. A larger training experiment, controlled decoding comparisons and independent evaluation are required before claiming conversational quality. BLEU, ROUGE, Distinct-n, repetition-rate and systematic language consistency scores have not been computed. No test-set generation or scoring was performed.

---

# 36. Dataset Permission, Metadata Update and Team Handover

**Status: Permission reported obtained; metadata update and technical handover verification PASS; actual sharing pending confirmation**  
**Evidence:** Hana's explicit permission confirmation and subsequent pasted console logs (after the notebook snapshot).

## 36.1 Permission scope and metadata history

Hana reported obtaining permission from the dataset owners and explicitly confirmed that the permission includes sharing within the team. The original freeze recorded `pending_confirmation`. The metadata now records `permission_obtained`. The latest update console log showed `Previous License Status: permission_obtained`, indicating that the status had already been changed before this final update. It is not evidence that the backup contains the original pre-permission version.

The final update code loads `dataset_metadata.json`, creates a backup outside the shared dataset folder if no backup exists, modifies permission fields and adds a UTC metadata-update timestamp. It writes a temporary file and uses `os.replace()` to replace the metadata, reloads the file and asserts the updated permissions. The reported path is:

```text
/content/drive/MyDrive/Multilingual_Dialogue_Generation/
  experiments/seq2seq/metadata_backup/dataset_metadata_original.json
  data/processed/anees_v1/dataset_metadata.json
```

The permission fields in the supplied update code are:

```json
{
  "license_status": "permission_obtained",
  "license_details": {
    "permission_source": "Dataset owners",
    "permission_reported_by": "Hana",
    "academic_project_use": "permitted",
    "model_training": "permitted",
    "team_sharing": "permitted",
    "public_redistribution": "not_confirmed",
    "permission_evidence": "Retained separately by Hana",
    "independently_verified": false
  }
}
```

The metadata timestamp is generated at execution, but its exact value was not printed in the supplied logs. The permission evidence itself is retained separately according to the update, not embedded in this documentation or independently reviewed. Because the previous status was already updated, the file named `dataset_metadata_original.json` should be described as a backup of the metadata available when first created, not guaranteed original freeze bytes. Earlier code may also have created a backup inside the dataset folder; inspect the current listing before sharing and retain any additional backup outside the release folder rather than assuming exactly six files remain.

## 36.2 Post-update integrity evidence

The user supplied the following output after running the update and re-verification:

```text
Previous License Status: permission_obtained
License Status: Permission Obtained
Academic Project Use: PERMITTED
Model Training: PERMITTED
Team Sharing: PERMITTED
Public Redistribution: Not Confirmed
Metadata Verification: PASS
Dataset Metadata Update: PASS
TRAIN Integrity: PASS
VALIDATION Integrity: PASS
TEST Integrity: PASS
Dataset Version: 1.0
Total Samples: 691885
License Status: permission_obtained
Technical Handover Verification: PASS
```

The supplied logs show the three JSONL integrity checks passed against the original freeze hashes. The dataset text files retain version 1.0 and unchanged expected hashes; only metadata was updated. The total printed count is the expected frozen total, not a new independently counted total. The exact metadata hash is expected to change. This documentation does not claim the more verbose proposed Cell 22 output was observed: the user supplied the shorter verification output above.

## 36.3 Release package and access policy

The original delivery plan was a named-recipient Viewer share of the final processed folder on Drive, not the raw local Anees clone. The latest preferred delivery is a private team ZIP via Telegram with the README and shared benchmark included (Section 47). The core six-file package is:

| File | Purpose |
|---|---|
| `train.jsonl` | 548,748 training samples |
| `validation.jsonl` | 67,710 validation samples |
| `test.jsonl` | 75,427 held-out test samples |
| `dataset_metadata.json` | Version, hashes, configuration and reported permission status |
| `extraction_summary.csv` | Sample extraction and deduplication counts |
| `final_sample_summary.csv` | Final per-language/split distribution |

The six files are sufficient to consume the dataset; the semantic matching embeddings, raw data, candidate-score bank and pilot-specific tokenizer are not required training dependencies for the other models. Include the README and fixed benchmark for consistent use and final generation comparison; share technical documentation separately. No public Drive access or public redistribution is assumed permissible. The team-sharing action and recipients' successful access have not yet been confirmed.

## 36.4 Shared schema and model-owner contract

Each sample contains `sample_id`, `conversation_id`, `language`, `split`, `context` (0–2 previous utterances), `input`, `response`, and zero-based `target_turn_index`. Use the context and input as conditioning information; the response is the target. The language field conditions the expected output. The IDs support traceability and matching predictions across models.

All model owners must retain the existing train/validation/test separation, verify hashes, fit any trainable tokenizer only on training, and use validation for tuning. Pretrained-model tokenizers should remain compatible with their checkpoint. Report any subset, truncation, architecture-specific prompt/serialization, and tokenizer choices. Use the same final evaluation examples and agreed metrics, with language breakdowns. If computational constraints require a common subset for a controlled comparison, agree on and publish its manifest rather than silently re-splitting. Keep final test evaluation separate from development.

The pilot demonstrates that the shared data can support a functioning recurrent training loop; it does not certify that all examples are high quality or that all three models will learn equally well. The team can work in parallel on the frozen files; Hana has since completed full training, selection and final evaluation (Sections 37–46).

---

# 37. Scale v1 — 100K Training and Checkpoint Recovery Design

**Status: Completed; restart/resume equivalence not independently tested.**  
**Evidence:** `03_seq2seq_lstm_attention (2)(1).ipynb`, physical cells 23–27.

## 37.1 Experimental design

The scale experiment was executed to determine whether the recurrent baseline benefited from more training data before committing to the complete corpus. A fixed-seed reservoir selected 50,000 Arabic and 50,000 English training examples from the frozen train file. The exact pilot tokenizer, architecture and 2,000 validation examples were retained. The model was initialized from scratch, rather than continuing the pilot checkpoint. The independent reservoir does not guarantee that all 20K pilot examples are contained in the 100K subset.

| Setting | Pilot v1 | Scale v1 | Full v1 (Section 39) |
|---|---:|---:|---:|
| Training examples | 20,000 | 100,000 | 548,748 |
| Arabic | 10,000 | 50,000 | 271,421 |
| English | 10,000 | 50,000 | 277,327 |
| Fraction of frozen training split | 3.65% | 18.22% | 100% |
| Development validation samples | 2,000 | 2,000 | 2,000 |
| Batch size | 32 | 32 | 32 |
| Batches per epoch | 625 | 3,125 | 17,149 |
| Epochs completed | 3 | 6 | 6 |
| Optimizer updates (derived) | 1,875 | 18,750 | 102,894 |
| Early-stopping patience | None | 2 | 2 |
| Learning rate | 0.001 | 0.001 | 0.001 |
| Parameters | 5,984,960 | 5,984,960 | 5,984,960 |

The seed was 42, dropout 0.2, embedding dimension 128, encoder hidden dimension 128 per direction, decoder dimension 256 and attention dimension 128. Teacher forcing, padding-masked cross-entropy and gradient clipping at 1.0 were preserved. The tokenizer was fitted only on the original pilot training subset; no validation or test vocabulary fitting occurred. Scaling changes both data coverage and optimizer update count, so it is not an isolated estimate of the causal benefit of dataset size.

## 37.2 Observed training results

| Epoch | Train loss | Validation loss | Validation PPL | English loss | Arabic loss | Seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5.1523 | 4.5067 | 90.6179 | 4.2974 | 4.7419 | 98.9337 |
| 2 | 4.4411 | 4.2523 | 70.2684 | 4.0712 | 4.4560 | 99.0948 |
| 3 | 4.2167 | 4.1397 | 62.7824 | 3.9759 | 4.3238 | 101.1676 |
| 4 | 4.0840 | 4.0880 | 59.6232 | 3.9258 | 4.2704 | 99.5374 |
| 5 | 3.9852 | 4.0526 | 57.5455 | 3.8945 | 4.2303 | 101.4101 |
| 6 | 3.9082 | 4.0331 | 56.4349 | 3.8749 | 4.2109 | 99.9952 |

All six epochs saved a new best model and latest checkpoint; early stopping was configured but did not activate. Total reported training and validation duration: 600.1386 s (approximately 10 minutes). Final English PPL was 48.1789 and Arabic PPL 67.4192. The development loss and PPL improved compared with Pilot v1; actual response quality did not improve uniformly.

## 37.3 Checkpoint strategy and reproducibility

`scale_v1/` stores its train manifest, model configuration, tokenizer, training history, best weights and latest checkpoint. The latter includes model and optimizer state, completed epoch, history, best loss, early-stopping counter and PyTorch CPU/CUDA and DataLoader generator states. Checkpoints are written with temporary-file replacement. A configuration check prevents loading incompatible saved runs. The full experiment subsequently uses the same scheme. A completed uninterrupted training run and successful checkpoint loading are recorded; a deliberate interruption followed by a numerical comparison with uninterrupted training is not recorded. Exact bitwise reproducibility across devices and library versions is not established.

The model produced greedy predictions on the same 20 validation examples used in the pilot generation file. Some improved, including a sympathetic response to a headache complaint; other responses remained generic or repetitive. An Arabic example about purchasing a home produced a repeated statement about liking dogs. This motivated decoding experiments rather than declaring the model complete on the basis of loss alone.

Artifacts under `experiments/seq2seq/scale_v1/`: `train_manifest.csv`, `tokenizer.json`, `model_config.json`, `best_model.pt`, `last_checkpoint.pt`, `training_history.csv`, `pilot_vs_scale_comparison.png`, `generation_comparison.csv`. The recorded save operations are evidence of the run, not independently inspected Drive files.

## 37.4 Historical pilot artifact inventory and replay

```text
experiments/seq2seq/
├── metadata_backup/
│   └── dataset_metadata_original.json
└── pilot_v1/
    ├── train_manifest.csv
    ├── validation_manifest.csv
    ├── tokenizer.json
    ├── token_length_analysis.csv
    ├── token_length_distribution.png
    ├── truncation_analysis.csv
    ├── model_config.json
    ├── best_model.pt
    ├── last_checkpoint.pt
    ├── training_history.csv
    ├── pilot_training_curves.png
    └── pilot_generated_responses.csv
```

For pilot replay, use the original JSONL hashes, saved sample manifests, tokenizer and configuration; restore seed and ordering, noting that the smoke tests consume RNG and shuffle-generator state. Restore the actual source encoding and architecture before loading weights. Exact numerical reproducibility across runtimes is not established. These paths are derived from inspected code and reported outputs, not independent inspection of Drive contents.

---

# 38. Decoding Strategy Development and Initial Evaluation

**Status: Completed on Scale v1.**  
**Evidence:** same notebook, cells 28–31.

## 38.1 Autoregressive generation design

The same trained Scale v1 weights were loaded for three decoding variants. The encoder runs once, and each beam maintains a token sequence, accumulated log probability, recurrent hidden/cell state and completion flag. At each step, the decoder consumes the last generated token, attends to masked encoder outputs, projects to vocabulary logits, and selects candidate continuations. PAD, UNK, BOS, language tags and SEP are excluded from generation; EOS remains available. Candidate sequences are ranked by cumulative log probability divided by `((5 + L) / 6)^alpha`, where L is generated sequence length excluding BOS. Completed beams are retained, generation stops when all surviving beams have ended or 47 decoding steps are reached, and the final response excludes BOS/EOS. The no-repeat rule blocks a token that would recreate an existing token n-gram; a controlled unit case returned the expected banned token.

| Strategy key | Beam width | No-repeat token n-gram | Length penalty alpha |
|---|---:|---:|---:|
| `greedy` | 1 | 0 (disabled) | 0.0 |
| `constrained_greedy` | 1 | 3 | 0.0 |
| `constrained_beam` | 4 | 3 | 0.6 |

Language is explicitly supplied through source serialization; no target-script hard mask or standalone language classifier was added. Word-level repetition metrics are distinct from token-level constraints: different token sequences may decode into the same words, and repeated words or bigrams need not contain repeated trigrams. Beam search is approximate, not an exhaustive search over all sequences.

## 38.2 Evaluation definitions

The first 20 validation examples per language formed a 40-example development generation subset (120 outputs). `get_words` applies Unicode regex `\w+` to case-folded text. Word trigram repetition is the proportion of outputs with a duplicated within-response word trigram. Distinct-n is unique word n-grams divided by total n-grams across the response collection for that language/strategy. Empty response means an empty or whitespace-only string. EOS completion measures generation termination via EOS. Script matching counts alphabetic Unicode Arabic and Latin characters; the expected script must comprise at least 80% of these counted characters. This is a heuristic, not a full language identification or correctness measure. Timing is elapsed generation time on the recorded runtime, not network/UI latency.

| Language | Strategy | Repetition % | EOS % | Distinct-1 | Distinct-2 | Words | Latency ms |
|---|---|---:|---:|---:|---:|---:|---:|
| AR | Greedy | 15 | 85 | .3084 | .4058 | 11.35 | 25.23 |
| AR | C. Greedy | 5 | 95 | .4651 | .7039 | 8.60 | 19.15 |
| AR | C. Beam | 0 | 100 | .6000 | .7571 | 4.50 | 69.98 |
| EN | Greedy | 15 | 100 | .3293 | .5306 | 8.35 | 16.64 |
| EN | C. Greedy | 5 | 100 | .3494 | .5616 | 8.30 | 13.01 |
| EN | C. Beam | 0 | 100 | .4874 | .7475 | 5.95 | 52.04 |

All 120 outputs were nonempty and matched the expected script. The beam variant reduced observed trigram repetition, but produced shorter responses and sometimes less relevant content. No decoding strategy was finalized at this stage. Metrics are descriptive of a small development sample. Artifacts in `scale_v1/decoding_experiments/`: `decoding_comparison.csv`, `decoding_metrics.csv`, `decoding_detailed_results.csv`.

---

# 39. Full v1 — Complete Training Split and Scaling Comparison

**Status: Completed.**  
**Evidence:** same notebook, cells 32–35; user-supplied comparison plots and outputs.

## 39.1 Memory-efficient dataset construction

The frozen train file was hash-checked before reading. `CompactDialogueDataset` streams JSONL rows into preallocated int16 arrays of shapes `(548748, 96)` for sources and `(548748, 48)` for targets, with separate int16 lengths. Each row is encoded using the unchanged pilot tokenizer, recent context, source language token and target BOS/EOS conventions. Records must have split `train`, valid language labels, and no conversation ID belonging to the pilot validation subset. At access time only the valid prefix is converted to PyTorch long tensors and dynamically padded by the existing collator. The 8,000-token vocabulary fits in signed int16. The resulting arrays occupied 152.81 MiB (array payload, not total Python or GPU memory). All 548,748 examples were encoded, with the expected 277,327 English and 271,421 Arabic counts. There were 17,149 training batches per epoch.

The model and Adam optimizer were freshly initialized with seed 42. The configuration preserved the architecture, initial learning rate 0.001, maximum six epochs and patience two; it records the train and tokenizer hashes and PyTorch version. Validation remained the same 2,000 examples to support controlled comparisons. The full run stores a separate configuration and checkpoint set rather than replacing pilot/scale assets.

## 39.2 Full training history

| Epoch | Train loss | Validation loss | Validation PPL | EN loss | AR loss | EN PPL | AR PPL | Seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.4459 | 3.9208 | 50.4424 | 3.7730 | 4.0871 | 43.5099 | 59.5649 | 539.9460 |
| 2 | 4.0037 | 3.7672 | 43.2588 | 3.6287 | 3.9229 | 37.6640 | 50.5481 | 541.0919 |
| 3 | 3.8851 | 3.6933 | 40.1767 | 3.5666 | 3.8357 | 35.3972 | 46.3259 | 543.1324 |
| 4 | 3.8159 | 3.6446 | 38.2673 | 3.5152 | 3.7901 | 33.6239 | 44.2586 | 544.1754 |
| 5 | 3.7676 | 3.6153 | 37.1636 | 3.4947 | 3.7510 | 32.9398 | 42.5632 | 541.7443 |
| 6 | 3.7317 | 3.5878 | 36.1534 | 3.4692 | 3.7211 | 32.1107 | 41.3100 | 542.1789 |

Every epoch improved the development validation loss and saved both best and latest checkpoints. The epoch limit was reached without triggering early stopping. Recorded total duration: 3,252.2688 s (54 min 12 s). Validation loss continued decreasing, with diminishing improvements. Validation loss lower than train loss is compatible with dropout during training and differences in sample distribution; it is not itself evidence of leakage or of perfect generalization.

## 39.3 Comparison of the three training budgets

| Experiment | Best epoch | Best development loss | PPL | EN loss | AR loss | Total seconds |
|---|---:|---:|---:|---:|---:|---:|
| Pilot — 20K | 3 | 4.8301 | 125.2253 | 4.5742 | 5.1179 | 63.8114 |
| Scale — 100K | 6 | 4.0331 | 56.4349 | 3.8749 | 4.2109 | 600.1386 |
| Full — 548K | 6 | 3.5878 | 36.1534 | 3.4692 | 3.7211 | 3252.2688 |

Full vs pilot: approximately 25.72% lower development loss and 71.13% lower PPL. Full vs scale: approximately 11.04% lower loss and 35.94% lower PPL. The Arabic–English loss gap decreased from 0.5437 (pilot) to 0.3360 (scale) and 0.2519 (full). These comparisons use an identical tokenizer and validation subset; training budgets and optimizer steps differ. They support feasibility and improved next-token modeling, but not a claim that all gains are due to data volume or that generation quality is sufficient for production.

Files under `full_v1/`: `tokenizer.json`, `model_config.json`, `best_model.pt`, `last_checkpoint.pt`, `training_history.csv`, `all_experiments_comparison.csv`, `all_experiments_comparison.png` (train, validation and PPL curves). The pilot and scale artifacts remain available. No deliberate interrupted-run recovery test or full-corpus token truncation remeasurement is recorded.

---

# 40. Full Model Generation and Context Ablation

**Status: Completed.**  
**Evidence:** same notebook, cells 36–41.

## 40.1 Qualitative and paired generation experiments

The full best checkpoint generated 24 outputs (eight custom prompts × three strategies) and another 120 outputs on the same 40 development examples used for the scale decoding experiment. The scale and full outputs were joined one-to-one by sample ID, language and strategy, creating 120 paired comparisons. This permits paired descriptive comparisons rather than comparing different inputs. Example observations:

| Prompt | Earlier or alternative output | Full model observation |
|---|---|---|
| What is your favorite hobby? | Pilot: I'm a good idea. | Greedy: I like to read. Beam: I like to cook. |
| مرحبا، كيف حالك؟ | Pilot: أنا أبلي بلاءً حسناً حسناً | All full strategies: أنا بخير، ماذا عنك؟ |
| هل تحب مشاهدة الأفلام؟ | Greedy repeated the phrase about liking movies | Beam: نعم، أنا أحب أفلام الرعب. |
| أشعر بالحزن اليوم. | — | All three: لماذا؟ لماذا؟ (short, repeated, weak empathy) |
| Smoking and drinking gives me severe headache. | Scale greedy: I'm sorry to hear that. | Full greedy: I'm not sure. I'm a vegetarian. (regression) |

A lower validation loss therefore did not guarantee a better reply for every individual dialogue.

## 40.2 Quantitative comparison on 40 shared examples

| Model | Language | Strategy | Repetition % | EOS % | Distinct-1 | Distinct-2 | Words | Latency ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Scale | AR | C. Beam | 0 | 100 | .6000 | .7571 | 4.50 | 69.9806 |
| Scale | EN | C. Beam | 0 | 100 | .4874 | .7475 | 5.95 | 52.0380 |
| Scale | AR | C. Greedy | 5 | 95 | .4651 | .7039 | 8.60 | 19.1524 |
| Scale | EN | C. Greedy | 5 | 100 | .3494 | .5616 | 8.30 | 13.0108 |
| Scale | AR | Greedy | 15 | 85 | .3084 | .4058 | 11.35 | 25.2261 |
| Scale | EN | Greedy | 15 | 100 | .3293 | .5306 | 8.35 | 16.6405 |
| Full | AR | C. Beam | 0 | 100 | .4536 | .5714 | 4.85 | 41.9840 |
| Full | EN | C. Beam | 0 | 100 | .4148 | .6957 | 6.75 | 61.3490 |
| Full | AR | C. Greedy | 5 | 100 | .4774 | .7259 | 7.75 | 15.0783 |
| Full | EN | C. Greedy | 20 | 100 | .3579 | .6059 | 9.50 | 17.9001 |
| Full | AR | Greedy | 15 | 100 | .4654 | .6763 | 7.95 | 17.5531 |
| Full | EN | Greedy | 20 | 100 | .3407 | .5741 | 9.10 | 20.7195 |

Each row contains 20 responses. All 240 outputs were nonempty and matched the expected script. Mean repetition (equal language weighting) changed from 15% to 17.5% for greedy, 5% to 12.5% for constrained greedy and remained 0% for beam. Full EOS completion reached 100% for all three strategies. Word diversity and generation speed were mixed. These findings motivated wider validation and learning-rate tuning.

Artifacts in `full_v1/`: `custom_generation_results.csv`, `decoding_comparison.csv`, `scale_vs_full_generation.csv`, `scale_vs_full_decoding_metrics.csv`, `scale_vs_full_decoding_metrics.png`.

## 40.3 Context ablation: does history help?

A paired evaluation selected all 1,714 examples with at least one preceding context turn from the 2,000-example development subset (862 EN, 852 AR). The full baseline weights were unchanged. The original context and an empty-context copy were encoded separately; identical target tensors were asserted for every pair. Both conditions used evaluation mode, teacher forcing, and the same loss implementation. Only prior context was removed, while the current input and language were retained.

| Metric | With context | Without context |
|---|---:|---:|
| Validation loss | 3.6080 | 3.6964 |
| PPL | 36.8907 | 40.3014 |
| English loss | 3.4898 | 3.5924 |
| Arabic loss | 3.7426 | 3.8149 |
| English PPL | 32.7808 | 36.3219 |
| Arabic PPL | 42.2079 | 45.3723 |

The absolute loss benefit was 0.0884, approximately 2.39% relative to the no-context condition; PPL decreased 8.46%. Both languages benefited, with a larger relative improvement in English. The experiment shows that providing prior utterances improves average reference-token prediction on this subset. It does not isolate attention's causal effect, prove semantic comprehension, or establish a benefit for every generated reply. It used Full v1, not the later tuned checkpoint. Result: `full_v1/context_ablation/context_ablation_results.csv`.

---

# 41. Controlled Learning-Rate Tuning

**Status: Completed.**  
**Evidence:** instructional cells 42–44 and user-supplied `Pasted text(20261207-004955).txt` with successful tuning logs.

Both trials restored the same completed epoch-6 full checkpoint, including Adam state, then explicitly set the trial learning rate. The balanced 100K training subset was reused for one additional epoch per trial. Seed 2026 was applied to PyTorch CPU/CUDA and a fresh DataLoader generator, giving the same intended sample ordering. Architecture, tokenizer, batch size and development validation set remained unchanged. This compares two continuation learning rates with equal budget; it does not compare from-scratch learning rates or guarantee numerical determinism. The trial examples are drawn from the original training split, not 100,000 new unique examples.

| Configuration | Additional samples | Train loss | Development loss | PPL | EN loss | AR loss | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full baseline | 0 | — | 3.5878 | 36.1534 | 3.4692 | 3.7211 | — |
| LR 0.001 | 100,000 | 3.6853 | 3.5957 | 36.4409 | 3.4732 | 3.7334 | 99.7783 |
| LR 0.0003 | 100,000 | 3.6470 | 3.5606 | 35.1851 | 3.4427 | 3.6932 | 102.3026 |

The 0.001 continuation worsened loss by 0.00791944 (about 0.22%); the 0.0003 continuation improved loss by 0.02714924 (about 0.76%), with PPL about 2.68% lower and improvements in both languages. Combined recorded trial duration: 202.08097 s. The smaller LR was preferred for subsequent evaluation; the worse continuation was excluded from expanded generation. The result is conditional on one seed, one subset and one continuation epoch. A smaller step size may help late-stage refinement; the mechanism is not established by this single experiment. No new architecture search or broad tuning sweep was conducted. Both trial checkpoints were saved separately and the original Full model was restored after the loop.

Artifacts under `tuning_v1/`: `lr_0.0010/checkpoint.pt`, `lr_0.0003/checkpoint.pt`, `tuning_results.csv`, `baseline_vs_tuning.csv`, `tuning_comparison.png`. The tuned checkpoint contains model/optimizer state, source epoch, configuration and trial results. Selected-model training history consists of six full epochs followed by one 100K continuation epoch, not seven full epochs. The selected trajectory has 102,894 + 3,125 = 106,019 optimizer updates (derived); pilot and scale training were separate experiments.

---

# 42. Full Validation and Expanded Generation Comparison

**Status: Completed.**  
**Evidence:** instructional cells 45–48 and user-supplied `Pasted text(20261207-005844).txt`.

The frozen validation file hash, all 67,710 rows, expected language distribution (33,567 AR; 34,143 EN) and unique sample IDs were checked. The validation loader used batch size 32, yielding 2,116 batches. Full baseline and tuned checkpoints were evaluated in inference/evaluation mode without weight updates. A separate 200-example generation subset (100 per language, seed 2027) was selected from validation conversations outside the original 2,000-example development subset. This provides new generation examples but remains part of the validation split used for selection, not the independent test.

| Metric | Full baseline | Tuned LR 0.0003 |
|---|---:|---:|
| Samples | 67,710 | 67,710 |
| Loss | 3.5850764 | 3.5546838 |
| PPL | 36.0561123 | 34.9767596 |
| English loss | 3.4524131 | 3.4240863 |
| Arabic loss | 3.7331940 | 3.7004950 |
| English PPL | 31.5764987 | 30.6945862 |
| Arabic PPL | 41.8124436 | 40.4673326 |
| Evaluation seconds | 28.3024 | 23.6678 |

Full-validation loss improvement: 0.0303926 (0.85%); PPL improvement approximately 2.99%. The tuning benefit observed on the small development subset persisted on the expanded validation set. Time differences may reflect warm-up and runtime conditions, not differences in network complexity.

## 42.1 Generation metrics on 1,200 responses

Two models × three strategies × 200 examples produced 1,200 outputs. All model/strategy/language groups contain 100 examples. The code verified unique `(model, sample_id, strategy)` keys. Every output was nonempty and matched the expected script. The recorded results follow.

| Model | Lang | Decoder | Repeat % | EOS % | Words | Distinct-1 | Distinct-2 | Latency ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | AR | C. Beam | 0 | 100 | 5.76 | .2083 | .3487 | 51.0810 |
| Baseline | EN | C. Beam | 1 | 100 | 6.13 | .2072 | .3840 | 51.8958 |
| Baseline | AR | C. Greedy | 18 | 96 | 9.43 | .2238 | .4496 | 16.7936 |
| Baseline | EN | C. Greedy | 18 | 100 | 8.77 | .1927 | .3810 | 14.5854 |
| Baseline | AR | Greedy | 34 | 95 | 10.48 | .1756 | .3238 | 19.5042 |
| Baseline | EN | Greedy | 20 | 100 | 8.78 | .1822 | .3638 | 16.6366 |
| Tuned | AR | C. Beam | 0 | 100 | 5.34 | .2341 | .4147 | 52.6545 |
| Tuned | EN | C. Beam | 0 | 100 | 6.49 | .2142 | .4208 | 47.5709 |
| Tuned | AR | C. Greedy | 12 | 98 | 8.85 | .2418 | .4650 | 15.9095 |
| Tuned | EN | C. Greedy | 12 | 100 | 9.05 | .1989 | .4099 | 13.4595 |
| Tuned | AR | Greedy | 25 | 97 | 9.03 | .2104 | .3985 | 17.9227 |
| Tuned | EN | Greedy | 13 | 100 | 8.77 | .1961 | .4093 | 14.8973 |

Across both languages, baseline vs tuned repetition was 27% vs 19% (greedy), 18% vs 12% (constrained greedy), 0.5% vs 0% (beam). The tuned beam is slower and produces shorter replies; constrained greedy yields more Arabic bigram diversity in this sample. Diversity ratios depend on response length and sample size. The 200-example comparison should not be equated to the earlier 40-example experiment.

## 42.2 Error analysis and data-quality implications

Several actual displayed examples show the limitations of optimizing next-token loss. Given `Besides Chinese, I can speak English and French.`, the tuned greedy output `What language is it?` asks for already stated information, while tuned beam returns `That's great.` (plausible but generic). A conversation mentioning a favorite band and listening at the pool prompted `أنا أحب السباحة أيضاً` (beam), capturing the pool theme rather than the band. In another example the input `أنا حقاً معجب كبير بموسيقى الريف` had reference `أنا معجب بالبيتزا، أحببتها!`, an apparent topic mismatch already in the dataset. Generated responses were not consistently appropriate, and reference quality itself can be poor. These are observed examples, not a new representative dataset audit.

Artifacts in `model_selection_v1/`: `generation_eval_samples.jsonl`, `full_validation_comparison.csv`, `expanded_generation_results.csv`, `expanded_generation_metrics.csv`. The two model candidates used the same inputs and comparable settings. No test generation data was used for the selection stage.

---

# 43. Automatic Lexical and Semantic Evaluation

**Status: Completed.**  
**Evidence:** instructional cells 49–50 and 52–54; user-reported outputs.

## 43.1 Metrics and implementation

SacreBLEU 2.6.0 was installed. For BLEU, both generated and reference text were NFC-normalized, tokenized by the case-folded Unicode word regex, joined with spaces, then passed to `sacrebleu.corpus_bleu(..., tokenize="none")` per language/configuration. ROUGE-L is the mean per-example longest-common-subsequence F1 of these word tokens, multiplied by 100. chrF is `sacrebleu.corpus_chrf` with the library defaults on the original text. BLEU, ROUGE-L and chrF are reported on a 0–100 scale; the Arabic word tokenizer is not morphological segmentation. A single reference is available per sample; many valid alternative replies may receive low overlap. These scores nevertheless also reflect genuine contextual errors, as the qualitative examples demonstrate.

The semantic model was `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions, maximum sequence length 128, normalized vectors, CUDA device). It encoded 805 unique predictions/references in 13 batches of 64; cached normalized embeddings were mapped back to the 1,200 outputs. Cosine similarity was computed as a clipped dot product in [-1,1], with a zero score for an empty prediction/reference. The model was used as an evaluation instrument, not as part of LSTM generation or weight updates. Unauthenticated Hugging Face requests and a renamed embedding-dimension method generated warnings, but the download, loading and evaluation succeeded. Similarity is not accuracy and is not a direct measure of relevance to dialogue history. Exact model revision and semantic-library version for this run were not printed.

## 43.2 Results (100 examples in each row)

| Model | Lang | Decoder | BLEU | ROUGE-L | chrF | Mean cosine | Median cosine | SD cosine |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | AR | C. Beam | .9431 | 8.1041 | 10.1667 | .2794 | .2581 | .1869 |
| Baseline | EN | C. Beam | 1.4742 | 13.0036 | 10.1009 | .2580 | .2327 | .1910 |
| Baseline | AR | C. Greedy | .4016 | 8.1380 | 12.4143 | .2993 | .2947 | .1679 |
| Baseline | EN | C. Greedy | 1.3852 | 13.6998 | 11.0394 | .2644 | .2447 | .1630 |
| Baseline | AR | Greedy | .3504 | 7.6377 | 11.6773 | .2886 | .2934 | .1732 |
| Baseline | EN | Greedy | 1.3741 | 13.2916 | 10.7476 | .2654 | .2447 | .1611 |
| Tuned | AR | C. Beam | .3107 | 6.9723 | 8.5427 | .2796 | .2657 | .1759 |
| Tuned | EN | C. Beam | 1.6221 | 13.2111 | 10.4394 | .2672 | .2288 | .1940 |
| Tuned | AR | C. Greedy | .4332 | 8.6626 | 11.8234 | .2908 | .2702 | .1625 |
| Tuned | EN | C. Greedy | 2.0243 | 15.3792 | 12.1046 | .2764 | .2474 | .1832 |
| Tuned | AR | Greedy | .4195 | 8.6267 | 11.4317 | .2835 | .2608 | .1647 |
| Tuned | EN | Greedy | 2.0181 | 15.3074 | 11.9516 | .2813 | .2577 | .1808 |

The tuned constrained-greedy variant achieved the highest lexical scores within the tuned model in both languages and the highest mean cosine averaged over its two languages (0.2836 vs 0.2824 greedy and 0.2734 beam). However, baseline variants retained advantages in some Arabic measures. The absolute BLEU scores are very low and the semantic similarities modest, without a validated accuracy threshold. The automatic metrics favored constrained greedy provisionally, whereas repetition control favored beam. Selection was deferred until human evaluation. No statistical significance claim was made.

`automatic_generation_metrics.csv`, `semantic_detailed_results.csv`, `semantic_evaluation_summary.csv` and `combined_validation_metrics.csv` were reported saved under `model_selection_v1/`. The combined table uses one-to-one joins on model, strategy and language and contains 12 groups. Equal-language arithmetic means of BLEU and chrF are macro summaries, not recomputed corpus scores. Perplexity is tokenization-dependent and cannot be directly compared across different tokenizers.

---

# 44. Blind Human Evaluation and Model Selection

**Status: Completed for the planned validation review; limited to one submitted rating file.**  
**Evidence:** cell 51 preparation, actual supplied `blind_human_review_completed.csv`, and user-reported cell 55 output.

## 44.1 Review protocol

Seed 2028 selected 12 Arabic and 12 English sample IDs from the 200-example validation generation set. Six configurations (two checkpoints × three decoders) yielded 144 review rows. The rows were randomized and assigned opaque `REVIEW_###` IDs. The public reviewer file showed language, context, input and generated response, but did not include model/decoder identity or reference text. The mapping was stored separately. The rating criteria were:

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| Contextual relevance | Unrelated | Partially relevant or very generic | Clearly relevant |
| Fluency | Unintelligible | Understandable with errors or awkward phrasing | Natural and grammatical |
| Coherence | Illogical or contradictory | Partially logical | Logical and coherent |
| Repetition present | No unjustified repetition | Unjustified repetition | Not applicable |

The reviewer was instructed to preserve IDs and source columns, fill all ratings and optionally add notes. The first attempt to execute cell 55 raised `AssertionError: Human review has not been completed yet.` because the completed file had not yet been placed at the required path. This was a dependency check, not a model error. After the completed CSV was supplied and placed on Drive, the analysis passed. The analysis verified 144 unique matching review IDs, valid numeric rating ranges and exactly 12 rows per configuration/language. The supplied CSV was independently inspected for this documentation: 144 rows, 144 unique review IDs, no missing required ratings, 72 rows per language. The private mapping is not attached here; per-configuration attribution relies on the reported cell 55 join. The record supports one completed rating file, not inter-rater reliability or multiple independent ratings. Blinding reduces identity bias but repeated predictions and shared prompts may still be recognizable.

## 44.2 Recorded human results

| Model | Lang | Decoder | Relevance /2 | Fluency /2 | Coherence /2 | Repetition % |
|---|---|---|---:|---:|---:|---:|
| Baseline | AR | C. Beam | .9167 | 1.8333 | 1.0000 | 0 |
| Baseline | EN | C. Beam | 1.1667 | 1.8333 | 1.2500 | 0 |
| Baseline | AR | C. Greedy | .5000 | 1.5000 | .4167 | 33.3333 |
| Baseline | EN | C. Greedy | .5833 | 1.7500 | .6667 | 16.6667 |
| Baseline | AR | Greedy | .5000 | 1.5833 | .4167 | 33.3333 |
| Baseline | EN | Greedy | .5833 | 1.7500 | .5833 | 25.0000 |
| Tuned | AR | C. Beam | .8333 | 2.0000 | .9167 | 0 |
| Tuned | EN | C. Beam | 1.2500 | 1.6667 | 1.2500 | 0 |
| Tuned | AR | C. Greedy | .7500 | 1.5000 | .5000 | 8.3333 |
| Tuned | EN | C. Greedy | .9167 | 1.7500 | .8333 | 0 |
| Tuned | AR | Greedy | .8333 | 1.5000 | .5000 | 16.6667 |
| Tuned | EN | Greedy | .9167 | 1.7500 | .8333 | 8.3333 |

Each row has 12 responses. Overall across all 144 ratings: relevance 0.8125/2, fluency 1.701389/2, coherence 0.763889/2, human repetition 11.8056% (17/144). Directly calculated language summaries from the submitted CSV:

| Language | Relevance | Fluency | Coherence | Repetition % |
|---|---:|---:|---:|---:|
| AR (72) | .7222 | 1.6528 | .6250 | 15.2778 |
| EN (72) | .9028 | 1.7500 | .9028 | 8.3333 |

The main quality bottleneck is relevance and coherence rather than basic fluency. Human repetition is not equivalent to automatic repeated-word-trigram detection. Within the tuned model, switching from constrained greedy to constrained beam improved mean human relevance from 0.8333 to 1.0417, fluency from 1.6250 to 1.8333, coherence from 0.6667 to 1.0833, and repetition from 4.17% to 0%. These are descriptive comparisons on 24 shared prompts, not population-level statistical effects.

## 44.3 Final decision before test evaluation

| Metric | Baseline + C. Beam | Tuned + C. Beam |
|---|---:|---:|
| Full validation loss | 3.5851 | **3.5547** |
| Full validation PPL | 36.0561 | **34.9768** |
| Human relevance (24 outputs each) | 1.0417 | 1.0417 |
| Human fluency | 1.8333 | 1.8333 |
| Human coherence | **1.1250** | 1.0833 |
| Human repetition | 0% | 0% |
| Automatic trigram repetition (200 outputs each) | 0.5% | **0%** |
| Mean cosine (equal-language mean) | .2687 | **.2734** |
| Mean Distinct-2 (equal-language mean) | .3664 | **.4178** |

**Selected:** `tuned_lr_0.0003` with `constrained_beam`. The choice prioritizes human-rated relevance, fluency, coherence and repetition over lexical overlap alone, with full-validation loss, diversity and automatic repetition favoring the tuned checkpoint. Baseline beam has a slightly higher human coherence rating; the tuned model does not dominate every metric. The human comparison is too small and limited in reviewer coverage to establish statistical superiority. The selection was an engineering tradeoff on validation evidence and was made before test evaluation.

Artifacts under `model_selection_v1/human_review/`: `blind_human_review.csv`, `private_review_mapping.csv`, `blind_human_review_completed.csv`, `human_evaluation_summary.csv`, `human_evaluation_detailed.csv`. Only the blind input file is for reviewers before rating; do not expose the private mapping to them. This dialogue-output review is distinct from the earlier dataset-quality and leakage-label audits, which remain AI-assisted and not independently human-verified.

---

# 45. Final Model Freeze and Complete Held-out Test Evaluation

**Status: Completed.**  
**Evidence:** user-reported instructional cells 56–58 outputs.

## 45.1 Frozen configuration

The final model was loaded from the selected tuned checkpoint, and the selection metadata was saved before evaluating the held-out test. The selected state dictionary was copied to a separate weights file and compared tensor-for-tensor with the loaded model. The reported verification passed.

| Configuration | Frozen value |
|---|---|
| Model version | 1.0 |
| Architecture | Seq2Seq bidirectional LSTM encoder, LSTM decoder, additive attention |
| Trainable parameters | 5,984,960 |
| Vocabulary | 8,000; shared pilot byte-level BPE |
| Embedding / encoder per-direction / decoder / attention | 128 / 128 / 256 / 128 |
| Dropout / batch size | 0.2 / 32 |
| Maximum source / target length | 96 / 48 tokens |
| Context | Up to two previous utterances plus current input |
| Main training | 548,748 examples × 6 epochs, Adam LR 0.001 |
| Continuation | 100,000 training examples × 1 epoch, Adam LR 0.0003 |
| Selected decoder | Constrained beam search; width 4; no-repeat token trigram; alpha 0.6 |
| Language conditioning | Explicit `ar` or `en` |
| Source checkpoint | `tuning_v1/lr_0.0003/checkpoint.pt` |
| Exported frozen state dict | `final_model_v1/model_weights.pt` |

Reported frozen weights SHA-256:

`e7c6c433fe0142f47475807510192f7100ede65dd357290a8b5b36d3e98ec3d7`

`final_model_v1/final_selection.json` records the architecture configuration, selected candidate/decoder, selection basis, source checkpoint hash, and selection-before-test flag. If a selection file already exists, the code checks equality; existing weights are verified against the selected model. The checkpoint and hash were reported by Hana and are not independently recomputed from Drive here. No change to the selected weights or decoder is planned after viewing test results; future variants would require a separately defined evaluation protocol.

## 45.2 Full test-set loss and perplexity

The original frozen test JSONL hash was checked; its 75,427 rows (37,993 EN; 37,434 AR), split labels, unique IDs and disjoint validation sample/conversation IDs passed assertions. The test loader had 2,358 batches. The earlier dataset verification established the full split separation for the implemented checks; these later assertions specifically rechecked validation–test identity separation. The final test was evaluated in evaluation mode with the same teacher-forced nonpadding token cross-entropy, without updating any weights. Token PPL is exp(mean token loss), not a beam-search generation metric.

| Metric | Full validation (67,710) | Held-out test (75,427) |
|---|---:|---:|
| Overall token loss | 3.5546838301 | 3.5667015427 |
| Overall PPL | 34.9767596195 | 35.3996361806 |
| English loss | 3.4240862940 | 3.4293819210 |
| Arabic loss | 3.7004950456 | 3.7194525331 |
| English PPL | 30.6945862077 | 30.8575644404 |
| Arabic PPL | 40.4673325766 | 41.2418094001 |
| Evaluation time (s) | 23.6678 | 27.5903 |

The test–validation loss difference is 0.0120177, about 0.34% relative to validation. The model retains similar token-prediction performance on held-out examples; there is no large observed gap in these metrics. This does not rule out residual leakage, domain bias or poor dialogue quality. Arabic token loss is still higher than English. The results are conditional on the frozen dataset and tokenizer. Outputs: `final_model_v1/test_evaluation/final_test_metrics.csv` and `final_test_metrics.json`.

---

# 46. Shared Test Generation Benchmark and Final Generation Evaluation

**Status: Completed for Hana's model; team adoption and cross-model comparison not confirmed.**  
**Evidence:** user-reported instructional cells 59–61 outputs.

## 46.1 Shared benchmark protocol

A deterministic 1,000-example balanced generation benchmark was created from the existing frozen test split (500 EN and 500 AR), using seed 2029 and candidates sorted by sample ID before sampling. The existing benchmark is reused if present, and each entry must exactly match its source test record. Unique IDs, counts and language balance were checked. The selection is at sample level; it does not require 1,000 distinct conversations. No training, tuning or new split is performed. This benchmark is a practical team evaluation choice, not an asserted course-mandated size.

```text
experiments/shared_test_evaluation/test_generation_benchmark.jsonl
```

Reported benchmark SHA-256:

`7b9caed82de0982372a9163c9e7c79c7105af220cfab8e7f3e9f8f562fa2317e`

Each example retains the original language, context, input, expected response, sample/conversation IDs and split metadata. For fair comparison, Sadek's scratch Transformer and Toqa's pretrained Transformer should generate exactly one prediction for each of the same 1,000 IDs after their own configurations have been finalized using validation. Zenab can join predictions by stable IDs and evaluate with consistent metrics. The reference must not be passed to the generator or used to tune the model. Keep this benchmark fixed; do not replace difficult examples. Report context truncation, tokenizers, hardware, decoding settings, and any failed or empty outputs. Token-level PPL with differing tokenizers is not directly comparable; common text-based generation metrics and human evaluation are better aligned for cross-model comparison. If the team later changes the dataset, this benchmark cannot automatically serve as its independent test without checking overlap and defining a new protocol.

## 46.2 Test generation results

The frozen model and selected decoder produced 1,000 outputs, with unique IDs matching the benchmark and 500 responses per language. The progress bar reported about 52 s elapsed. No additional models or decoding configurations were tested on this benchmark for selection. The semantic evaluation encoded unique texts in 25 batches. All metrics use the same definitions as the validation stage.

| Metric | Arabic (500) | English (500) | Equal-language mean / aggregate |
|---|---:|---:|---:|
| Empty response % | 0 | 0 | 0 |
| Repeated word trigram % | 0 | 1.4 | 0.7 |
| Expected script match % | 100 | 100 | 100 |
| EOS completion % | 99.8 | 100 | 99.9 |
| Average words | 5.302 | 6.416 | 5.859 |
| Distinct-1 | .1124 | .0851 | .09875 |
| Distinct-2 | .2385 | .2083 | .2234 |
| Average latency ms | 49.5983 | 54.0044 | 51.80135 |
| BLEU | .3834 | 1.3522 | .8678 |
| ROUGE-L | 7.4412 | 14.8128 | 11.1270 |
| chrF | 9.2626 | 9.6686 | 9.4656 |
| Mean cosine | .2707 | .2697 | .2702 |
| Median cosine | .2435 | .2436 | — |

There were seven outputs with repeated word trigrams (all English), zero empty responses, and 999 EOS-completed outputs. The 100% script match describes the heuristic on this sample, not perfect bilingual semantic accuracy. Average time is measured in Colab and excludes UI/network time, with no CPU benchmark yet. Mean BLEU/chrF and diversity values in the final column are language macro averages rather than a recalculated pooled corpus score; medians are not averaged. The low lexical scores and modest semantic similarity are limitations, not success metrics to be hidden.

## 46.3 Validation versus final test generation

| Metric (same selected configuration) | Validation 200 | Test 1,000 |
|---|---:|---:|
| Mean cosine | .2734 | .2702 |
| Mean ROUGE-L | 10.0917 | 11.1270 |
| Mean chrF | 9.4911 | 9.4656 |
| Word trigram repetition % | 0 | .7 |
| Expected script match % | 100 | 100 |
| Empty response % | 0 | 0 |
| EOS completion % | 100 | 99.9 |

The selected configuration maintains similar observed automatic generation performance on a larger held-out sample. Distinct-n ratios decline with increased sample size and depend on response length; this difference is not proof of reduced actual diversity. The blind human evaluation was performed on validation, not on the final test benchmark; its human ratings must not be presented as test-set ratings. A cross-model human review on the held-out benchmark can be coordinated by the evaluation lead if needed, without tuning from the results. No further training is planned for this frozen version.

Artifacts under `final_model_v1/test_evaluation/`: `test_generated_responses.csv`, `final_test_generation_metrics.csv`, `test_generation_detailed_results.csv`, plus the full test loss files. The shared benchmark is outside the model-specific folder so the other architectures can use the same examples.

---

# 47. Dataset Suitability Reassessment and Team Delivery

**Status: Anees v1.0 retained as the working shared academic baseline; internal release package defined; transfer and receipt not verified.**

## 47.1 Post-training reassessment

Hana raised the question of replacing the dataset after observing low contextual relevance, lexical overlap and semantic similarity. The original qualitative audit found poor ratings in 22 of 100 Arabic and 2 of 50 English sampled training conversations (AI-assisted ratings, not a representative independent human audit). The final model results confirm the existence of dialogue-quality problems, especially in contextual relevance and coherence, but do not isolate their cause. The 5.98M-parameter recurrent architecture trained from scratch, teacher-forcing objective, decoding tradeoffs, imperfect references and machine-translated Arabic are plausible interacting factors. The observed validation/test gap is small, but the absolute dialogue quality remains limited.

Anees remains a technically usable large bilingual multi-turn corpus for an academic comparison of LSTM, scratch Transformer and pretrained Transformer. It should not be described as a high-quality production-ready chatbot dataset or as fully leakage-free. Preserve the frozen v1.0 files and compare the other models before making causal claims. Independently review source conversation/reference quality on a new sample, preferably with stable IDs and blinded ratings, if time permits. This is distinct from the completed review of generated responses.

Potential alternatives were discussed, not executed: a different ready-made bilingual corpus; combining independent high-quality Arabic and English corpora (parallel translations are not required for same-language generation); translating an English dialogue corpus with stronger translation and review; combining/filtering multiple corpora; generating and validating synthetic dialogues; or creating a quality-filtered Anees v2. A narrower task-oriented scope or a different language pair would require team/course agreement. No replacement dataset has been selected, downloaded or used for retraining in this update. Any v2 would need a separately versioned pipeline, fresh leakage-aware splits, tokenizer/training decisions, and comparable evaluation for all three models. Do not optimize a replacement against the already inspected v1 test outcomes and then claim independence on that test.

## 47.2 Internal handover package

The latest discussion favors downloading the required files, placing them in one ZIP and sending it as a file to the private team Telegram group, rather than relying on cross-account Drive permissions. Drive remains the persistent backup. The package structure is:

```text
Anees_Dataset_v1.0.zip
└── Anees_Dataset_v1.0/
    ├── anees_v1/
    │   ├── train.jsonl
    │   ├── validation.jsonl
    │   ├── test.jsonl
    │   ├── dataset_metadata.json
    │   ├── extraction_summary.csv
    │   └── final_sample_summary.csv
    ├── README.md
    └── test_generation_benchmark.jsonl
```

The six dataset files total approximately 295 MiB for the three JSONL files before compression (234.49 + 29.13 + 31.75 MiB). The ZIP size is unknown until it is created. Include the existing dataset README with instructions updated to describe the benchmark; this master progress document is a separate detailed technical record. The exact README contents have not been supplied in this update. The pilot tokenizer, raw clone, semantic embedding shards, private review mapping, model-specific checkpoints and virtual environment are not shared-dataset dependencies. The internal academic/training/team-sharing permission is recorded as reported by Hana; public redistribution is not confirmed. Do not upload the dataset publicly on that basis.

## 47.3 Handover instructions for all model owners

- Use the frozen train, validation and test files; do not re-split. Verify counts and SHA-256 against metadata (Section 26), and the benchmark hash against Section 46.
- Fit any newly trained tokenizer on training data only. Use checkpoint-compatible tokenizers for pretrained models; the LSTM tokenizer is not mandatory for other architectures.
- Feed `context`, `input` and appropriate language conditioning to the generator; use `response` as target for training/reference for evaluation, never as an inference input.
- Use validation to choose model weights, hyperparameters and decoding configuration. Reserve the test file and shared benchmark for final evaluation, with exactly the same IDs and example texts.
- Return a machine-readable prediction table with sample ID, language, model/version, decoder, prediction, and optional timing/completion metadata; retain failures rather than dropping them. Report tokenizer, truncation, evaluation metric versions and device. Coordinate the shared text-based metrics with Zenab.
- Record any training subsets and their manifests. Separate token-level loss/PPL from generation quality, and do not directly rank different tokenizer PPL values as if they had equal units.
- Explain machine-translated Arabic and residual reference/leakage issues; do not imply the data is perfectly clean. Keep the package private within the permitted team.

A team announcement was drafted describing the data pipeline, final counts, LSTM progress, benchmark use and restrictions. The actual ZIP, delivery, access and receipt have not been observed; Hana must create/send it and obtain confirmation. If a team member already uses a different benchmark, coordinate before comparing published results. No other member's training outcome has been verified in this document.

---

# 48. Standalone Inference Export and Integration — Current Blocker

**Status: Frozen weights available; standalone export attempted but incomplete; independent inference, local testing and integration pending.**  
**Evidence:** proposed cells 62–63 and user-supplied Cell 62 traceback.

## 48.1 Planned inference interface

The next engineering objective is a standalone Python module that loads the exact evaluated model without running the training notebook. The proposed `generate(message, language, context=None)` interface accepts a nonempty message, `ar` or `en`, and a list of previous utterance strings. It keeps the most recent two prior utterances and invokes the existing `decode_response` with frozen settings. The return contract is a dictionary containing `response`, `token_count`, and `ended_with_eos`. The application should manage conversation history and pass the expected language. Automatic language detection, if later added at the interface, should be tested separately; it is not a feature already verified in the frozen generator. CPU/GPU device selection is intended through `SEQ2SEQ_DEVICE` or CUDA availability. This package should not need Sentence Transformers or SacreBLEU for normal inference.

Planned `final_model_v1/standalone/` contents: `inference.py`, `model_weights.pt`, `tokenizer.json`, `final_selection.json`, `requirements.txt`, `export_manifest.json`; `inference_parity_results.csv` after verification. The intended export first checks frozen weights and tokenizer hashes, copies assets, preserves constants and extracts the actual `truncate_ids`, `encode_source`, `Seq2SeqAttention`, `get_banned_tokens`, `beam_score` and `decode_response` definitions. It compiles the generated script, records dependencies and writes a hash/size manifest. This design avoids modifying evaluated model behavior.

## 48.2 Observed export failure and proposed fix

Cell 62 stopped during `inspect.getsource(obj)` with `OSError: source code not available`. The traceback comes from source introspection for a class defined in the Colab notebook's `__main__` module (Python 3.13 runtime). This is an export/source-recovery issue, not an error in trained weights or test results. The code reached the source-extraction stage after earlier asset operations; some output files may exist, but successful standalone module generation, manifest completion and syntax verification were not reported. Do not treat a partially populated standalone directory as release-ready.

The proposed repair uses `get_ipython().history_manager.input_hist_raw` and Python AST to locate the latest top-level definitions of the six required objects, retaining decorators (notably `@torch.inference_mode()`) and source order, then compiles the extracted code. The generated header should also import `torch.nn.functional as F` if required by extracted code. If execution history no longer contains the required definitions, recover them from the exact saved notebook instead of rewriting the architecture. Hana paused before executing the repair to discuss dataset suitability and handover. There is no reported successful rerun of Cell 62 or execution of Cell 63 at this cutoff. Do not restart the current runtime unnecessarily, retrain, or change frozen weights/decoder merely to export the code.

## 48.3 Acceptance tests and release checklist

1. Complete export with all six definitions and all required imports; verify Python compilation and load the frozen state dictionary with matching architecture and tokenizer. Verify file hashes and required manifest entries.
2. Run Cell 63 in a separate Python process with the same device and compare output dictionaries against notebook predictions for the six fixed smoke inputs (English/Arabic, empty history and two-turn history). Exact parity, nonempty response and script checks are expected, not yet measured. Parity proves equivalent behavior on tested inputs, not response correctness.
3. Test the standalone package on the Windows Python 3.11 environment, including CPU and GPU if available, verify dependency compatibility and document latency. Colab's torch build differs from local 2.11.0+cu128; do not assume exact pins are installable or compatible on every platform.
4. Add integration instructions for Basmala: call signature, context ordering, language values, response fields, error handling and known quality limits. Test valid/invalid input, long messages/truncation, repeated calls, Arabic text encoding and session history. Explicitly separate UI behavior from model generation.
5. Preserve model/test artifacts and dependency/source revision evidence. Package weights/tokenizer/code/config and smoke evidence only after verification. Any manifest should distinguish release payload files from subsequently generated evidence or cache files, and should be refreshed/verified if files change.
6. Coordinate with Zenab and the other model owners on final cross-model evaluation and evidence. Do not represent their results or integration as complete before observing them.

The current next executable work is the Cell 62 repair followed by Cell 63. Model training, validation selection and held-out test evaluation for the frozen v1 are complete. Standalone deployment is not yet complete.

---

# 49. Main Challenges and Findings

| Challenge | Finding or Solution | Status |
|---|---|---|
| Initial Python version | Migrated from Python 3.9 to 3.11.3 | Resolved |
| PyTorch download failures | Direct wheel download using curl | Resolved |
| PyTorch file integrity | SHA256 verification passed | Resolved |
| GPU compatibility | Successful CUDA tensor creation | Resolved |
| Limited Alexandria training size | Investigated and technically selected Anees | Resolved |
| Short Alexandria conversations | Anees provides longer multi-turn dialogues | Addressed |
| Invalid Anees records | Structural filtering implemented | Resolved |
| Exact within-language duplicates | Normalized conversation deduplication | Resolved for detected duplicates |
| Exact train/validation leakage | Matching training conversations removed | Resolved for implemented checks |
| Bilingual index misalignment | Manual and quantitative investigation | Identified |
| Arabic translation quality | Qualitative inspection and documented examples | Partially investigated |
| Disk storage shortage | Removed installation wheel and pip cache; later local cleanup | Addressed during preparation |
| Embedding model download failure | Recovered disk space and retried | Resolved |
| Semantic similarity validation | Controlled and actual conversation tests | Initial tests completed |
| Full cross-language leakage | Top-k retrieval, DP scoring, conservative quarantine and group splitting | Mitigated for detected pairs; residual risk |
| Dataset permission | Academic use/training/team sharing reported obtained; metadata updated | Internal permission recorded; public redistribution unconfirmed |
| Missing independent test set | Group-aware held-out test split produced | Resolved for project split |
| Local computational limitations | Hybrid VS Code and Colab workflow | Used successfully |
| Colab CPU runtime despite GPU selection | Reconnected to verified T4 runtime | Resolved for recorded run |
| Runtime state loss | Persistent CSV/NPZ manifests and recovery cells | Addressed |
| AI-assisted labeling and CSV identity mismatch | Explicitly documented; stable-key blinded human review recommended | Pending review |
| Large transitive evaluation group | Preserved entire group during balanced split | Addressed structurally; distribution limitation |
| Sample-level duplicate content | SHA-256 normalized tuple deduplication | Resolved for detected exact samples |
| Dataset version consistency | Frozen v1.0 metadata and file hashes; reverified after account switch and metadata update | Completed |
| Original Colab GPU limit | Shared Drive project accessed from second account; T4/read/write verified | Resolved for recorded session |
| Multilingual tokenization | Byte-level BPE fitted on training subset; six round-trip tests passed; reused for all LSTM runs | Complete for frozen model |
| Sequence length caps | 96/48 chosen using measured pilot truncation rates; preserved throughout | Frozen; full-corpus truncation analysis not recorded |
| LSTM/attention implementation | Forward/backward/gradient/attention checks passed | Completed for baseline |
| Generic and repetitive generation | Scale/full training, LR tuning, constrained beam; final test word trigram repetition 0.7% | Repetition mitigated; generic/contextual errors remain |
| Higher Arabic token loss | Measured separately; cause not isolated | Open |
| Training recovery | Scale/full checkpoint optimizer and RNG states saved; atomic writes | Implemented; deliberate resume-equivalence test not recorded |
| Context modeling | Paired ablation reduced development loss by 0.0884 with history | Measured token benefit; semantic understanding remains limited |
| Learning-rate selection | Controlled continuation trials favored 0.0003 | Completed |
| Automatic versus human metrics | Constrained beam preferred after human validation review | Selected; small sample and single submitted rating file |
| Held-out evaluation | Weights frozen before full test and 1,000-example generation benchmark | Completed |
| Dataset sharing | Core files + README + benchmark; private ZIP proposed | Delivery and receipt pending confirmation |
| Standalone export | Colab source introspection raised OSError; AST/history repair proposed | Blocked pending rerun and parity test |
| Local deployment | CPU/GPU environment compatibility and app contract | Pending |

---

# 50. Current Progress Summary

## Phase 0 — Environment Setup

- [x] Project structure creation.
- [x] Python 3.11 virtual environment.
- [x] Required library installation.
- [x] PyTorch CUDA installation.
- [x] SHA256 integrity verification.
- [x] CUDA runtime verification.
- [x] GPU tensor computation.
- [x] Jupyter Notebook kernel configuration.
- [x] Initial requirements file export.
- [x] Second Colab account access and GPU/Drive write checks.
- [ ] Refresh final dependency file after additional installations.

## Phase 1 — Dataset Pipeline

- [x] Candidate dataset research.
- [x] Alexandria dataset acquisition.
- [x] Alexandria exploratory data analysis.
- [x] Alexandria quality investigation.
- [x] Alexandria suitability assessment.
- [x] Anees dataset acquisition.
- [x] Raw bilingual text inspection.
- [x] Dataset file size analysis.
- [x] Conversation statistics.
- [x] Potential training pair calculation.
- [x] Initial Arabic translation quality inspection.
- [x] Invalid conversation detection.
- [x] Data normalization.
- [x] Conversation deduplication.
- [x] Exact within-language leakage removal.
- [x] Cleaning verification assertions.
- [x] Bilingual alignment investigation.
- [x] Multilingual embedding model installation.
- [x] Embedding model GPU verification.
- [x] Controlled semantic similarity testing.
- [x] Actual Anees conversation similarity testing.
- [x] Google Colab migration.
- [x] Larger semantic matching calibration sample.
- [x] Similarity threshold evaluation.
- [x] Full-dataset embedding generation.
- [x] Cross-language leakage investigation and mitigation.
- [x] Final train/validation/test splitting.
- [x] Context–response pair extraction.
- [x] Final technical split/sample integrity verification.
- [x] Automated quality screening and AI-assisted qualitative audit.
- [x] Targeted quality quarantine.
- [x] Full candidate retrieval and scoring.
- [x] Conversation grouping and detected-risk separation.
- [x] Sample-level deduplication.
- [x] Dataset v1.0 metadata and SHA-256 freeze.
- [ ] Independently human-verified calibration and quality review.
- [ ] Record exact source/model revisions and cloud package versions.
- [ ] Final dataset visualizations.
- [x] Academic usage, model training and internal team sharing permission reported obtained; metadata updated.
- [x] Post-update technical handover verification.
- [ ] Public redistribution permission (only if public release is planned).
- [x] Processed dataset export.
- [x] Shared test generation benchmark generated and checked.
- [x] Post-training dataset suitability discussion and handover package defined.
- [ ] Create/send private ZIP with README and benchmark; confirm team receipt and hashes.

## Phase 2 — Seq2Seq LSTM Model

- [x] Bilingual tokenizer.
- [x] Vocabulary construction.
- [x] Special token configuration.
- [x] PyTorch Dataset and DataLoader.
- [x] LSTM encoder.
- [x] LSTM decoder.
- [x] Attention mechanism.
- [x] Teacher forcing.
- [x] Training loop.
- [x] Validation loop.
- [x] Baseline training.
- [x] Controlled learning-rate experiments (0.001 versus 0.0003).
- [x] Best model checkpoint.
- [x] Autoregressive inference.
- [x] Pilot token-length analysis and truncation assessment.
- [x] Architecture forward/backward, gradient and attention verification.
- [x] Pilot loss/perplexity curves and per-language results.
- [x] Initial custom and validation greedy generation.
- [x] Preliminary qualitative error analysis.
- [x] Scale v1 training (100K) and pilot comparison.
- [x] Scale/full checkpoint resume logic implemented.
- [ ] Deliberate interrupted-run resume-equivalence test.
- [x] Full training on frozen 548,748-example train split (six epochs).
- [x] Three decoding strategies and paired scale/full generation metrics.
- [x] Context ablation on 1,714 development examples.
- [x] Full validation evaluation (67,710 examples).
- [x] Expanded validation generation (1,200 responses); lexical, semantic and decoding metrics.
- [x] Blind human validation evaluation (144 responses) and systematic error analysis.
- [x] Final tuned model and decoder selected and frozen before test.
- [x] Full held-out test loss/PPL (75,427 examples).
- [x] Final generation benchmark evaluation (1,000 responses).
- [ ] Cross-model evaluation and optional additional independent human/test review coordinated with team.
- [ ] Repair standalone export (Cell 62 OSError); verify manifest and syntax.
- [ ] Independent process inference parity (Cell 63).
- [ ] Local CPU/GPU compatibility and smoke testing.
- [ ] Application integration and model handover.
- [x] Cumulative documentation updated through full training, tuning, validation/human evaluation, final test and export blocker.
- [ ] Final documentation after successful standalone packaging, local testing and integration.

---

# 51. References and Development Evidence

## Dataset and Model Sources

1. Alexandria Dataset: https://huggingface.co/datasets/UBC-NLP/alexandria
2. Anees Dataset: https://github.com/aashrafh/anees-dataset
3. Multilingual MiniLM Embedding Model: https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
4. PyTorch: https://pytorch.org/
5. Google Colab: https://colab.research.google.com/
6. Hugging Face Tokenizers: https://huggingface.co/docs/tokenizers/
7. Hochreiter and Schmidhuber (1997), Long Short-Term Memory, Neural Computation 9(8), 1735–1780. (Background reference; PyTorch LSTM used.)
8. Bahdanau, Cho and Bengio, Neural Machine Translation by Jointly Learning to Align and Translate, arXiv:1409.0473. (Additive attention inspiration; implemented variant differs in attention placement.)

## Project Evidence

- NLP_Final_Project.pdf.
- NLP Plan.pdf.
- 01_dataset_exploration.ipynb.
- 02_anees_exploration.ipynb and its saved intermediate versions.
- requirements.txt.
- PyTorch installation and SHA256 verification outputs.
- CUDA runtime test outputs.
- Dataset summary tables.
- Domain distribution visualization.
- Conversation length histogram.
- Data cleaning verification outputs.
- Bilingual alignment investigation results.
- Semantic similarity heatmap.
- Actual conversation similarity results.

Additional evidence: latest `02_anees_exploration(7).ipynb` (positions 25–104), independent validation review/labeled CSV versions, quality audit summaries, 237 embedding shard outputs, retrieval and scoring summaries, split integrity output, extraction summary, final verification and dataset metadata output.

Additional model evidence: `03_seq2seq_lstm_attention (2).ipynb` (original pilot snapshot), `03_seq2seq_lstm_attention (2)(1).ipynb` (cells 1–41, including scale/full, decoding and context ablation), permission and metadata verification logs, `Pasted text(20261207-004955).txt` (tuning), `Pasted text(20261207-005844).txt` (expanded validation and generation), `blind_human_review_completed.csv` (actual submitted ratings), and user-pasted automatic/semantic/human analysis and final test outputs (cells 49–61). Cell 62 traceback documents the export blocker. The latest full notebook through cell 61, private mapping, standalone package, and cloud checkpoint bytes were not supplied for independent inspection. The team message and ZIP proposal describe intended transfer rather than proof of receipt.

Metric implementation references: SacreBLEU (`https://github.com/mjpost/sacrebleu`, version 2.6.0 in the run); BLEU, ROUGE-L (custom word-LCS F1), chrF, and normalized multilingual MiniLM cosine similarity as implemented in Section 43. These reference pointers describe the methods used, not fresh external verification of dataset licenses or library releases.

AI assistance has been used during planning, coding guidance, AI-assisted dataset labels and quality ratings, troubleshooting, preliminary qualitative response analysis, and documentation preparation. This assistance should be disclosed appropriately in the final submission in accordance with the course requirements.

---

# 52. Current Project Status and Conclusion

The shared dataset engineering pipeline is technically complete. Anees v1.0 contains 691,885 unique normalized context–response samples: 548,748 training, 67,710 validation, 75,427 test. Implemented integrity checks passed and the original split hashes were verified after metadata changes. Academic use, training and internal team sharing permission was reported by Hana; public redistribution is not confirmed. The dataset remains the working academic baseline after post-training reassessment, with significant limitations in Arabic translation quality, contextual consistency, reference quality and residual semantic leakage risk. The internal ZIP delivery package is defined but receipt has not been verified.

The Seq2Seq LSTM model has completed its planned training and evaluation. A shared 8,000-token byte-level BPE tokenizer and a 5,984,960-parameter bidirectional LSTM encoder/decoder with additive attention supported pilot (20K), scale (100K) and full (548,748) experiments. On the shared development set, validation loss improved from 4.8301 (pilot) to 3.5878 (full) and 3.5606 after a controlled 0.0003 learning-rate continuation. Context ablation showed that dialogue history improves average reference-token prediction. Expanded validation generation and blind human ratings led to selecting tuned weights with constrained beam search (width 4, token trigram constraint, alpha 0.6), rather than optimizing lexical overlap alone.

The final selection was frozen before test evaluation. Full-validation loss/PPL are 3.5547/34.9768 and held-out test loss/PPL are 3.5667/35.3996 across all 75,427 test samples. On a fixed balanced 1,000-example test generation benchmark, all responses were nonempty, script matching was 100%, word-trigram repetition 0.7%, and EOS completion 99.9%. Mean reference cosine similarity was 0.2702. These results demonstrate technically functioning bilingual generation and comparable held-out token modeling, not high-quality contextual conversation. Human validation ratings for the selected configuration (24 responses) are relevance 1.0417/2, fluency 1.8333/2 and coherence 1.0833/2, with zero observed unjustified repetition; they are not test-set human ratings or statistically established superiority. The other two architectures have not been evaluated in this record.

**Immediate next work:** complete the Cell 62 AST/history source-extraction repair; run Cell 63 independent-process parity tests; verify local CPU/GPU compatibility, dependency specifications, and the application inference contract; deliver the verified model package to Basmala. In parallel, create and privately transfer the six-file dataset folder with the existing README and frozen 1,000-example benchmark to the team, confirm hashes and receipt, and coordinate shared evaluation with Zenab. Do not retrain or change the frozen selection based on test outcomes. Maintain documentation of any future independently versioned dataset/model experiment.

**Current status:** Phase 0 operational (final dependency refresh outstanding); Phase 1 technically complete and ready for internal handover; Phase 2 training, optimization, validation/human selection and final held-out evaluation complete for Hana's model. Standalone export is not yet complete because of the observed source-extraction OSError. Local inference, application integration and confirmed team delivery remain outstanding. This document is updated through the latest observed work, not a final deployment acceptance report.

---

# 53. Standalone Export, Portability and Handover — December 7–8, 2026

**Status: Export completed; local CPU verified; local multilingual CUDA unresolved; application integration pending.** The Cell 62 source-introspection failure in Section 48 was superseded by the standalone export workflow using `notebooks/export_seq2seq.py`. Frozen weights, tokenizer and decoder settings remain unchanged (`tuned_lr_0.0003`, beam 4, no-repeat trigram, alpha 0.6; 5,984,960 parameters). The exported module is self-contained for inference; training data and embedding-model files are not required.

| Verification | Recorded result |
|---|---|
| Independent-process / saved-prediction parity (Colab) | 12/12 exact matches |
| Colab CPU/GPU portability | 6/6 matching cases; all EOS; mean CPU 273.1 ms, GPU 145.42 ms |
| Windows CPU (Python 3.11.3, torch 2.11.0+cu128, tokenizers 0.23.3) | English, Arabic and history smoke tests passed |
| Windows RTX 2050 (4 GB) | Initial English parity passed; later Arabic CUDA allocation/cuDNN-CUBLAS errors; disabling cuDNN did not resolve the failure |
| Export integrity | Both supplied ZIPs passed CRC and all five manifest-listed file size/SHA-256 checks in this documentation update |

The exact Windows GPU failure cause is not established. Use `SEQ2SEQ_DEVICE=cpu` **before importing** `inference`. The API is `generate(message, language, context=None)` with explicit `en`/`ar`, chronological prior utterances (last two used), and output fields `response`, `token_count`, `ended_with_eos`. The application must manage session history and language selection. Fresh CPU-only dependency installation and actual Basmala application integration remain unverified. No retraining or decoder changes were made.

**New model artifacts** (paths relative to inner project root unless noted):

- `notebooks/export_seq2seq.py`; `experiments/seq2seq/final_model_v1/export_verification/{saved_prediction_parity.csv,cpu_gpu_portability.csv}`.
- `experiments/seq2seq/final_model_v1/standalone/` and `models/Seq2Seq_LSTM_v1.0/`: `inference.py`, `model_weights.pt`, `tokenizer.json`, `final_selection.json`, `requirements.txt`, `export_manifest.json`.
- `experiments/seq2seq/final_model_v1/Seq2Seq_LSTM_v1.0.zip`; preserved backup `old/models/seq2seq/Seq2Seq_LSTM_v1.0.zip`.
- Supplied `Seq2Seq_LSTM_v1.0.zip`, `Seq2Seq_LSTM_v1.0_Handover.zip` (six export assets plus integration `README.md`), and `README_SEQ2SEQ.md`. Handover package prepared; recipient acceptance not confirmed.
- Dataset handover package `Anees_Dataset_v1.0.zip` reported prepared (six dataset files, README and fixed 1,000-example generation benchmark); actual transfer/receipt and archive contents not reverified here. Internal use permission remains reported, not independently verified.

# 54. Local Recovery and Integrity — December 8, 2026

Drive artifacts/notebooks were copied to the local nested project directory. `LOCAL_PROJECT_INVENTORY.txt` records **448 files, 2.211 GiB, zero scan errors**, excluding `venv`, raw repository `.git` and two `__pycache__` folders. It includes 237 embedding shards, 47 scoring chunks, eight retrieval NPZs, manifests, training checkpoints and evaluation artifacts. Empty top-level checkpoint/report directories do not imply missing models; actual outputs reside in `experiments/`. The preserved `old/` folder is not deleted. Local inventory/recovery was read-only.

The earlier local integrity run (`LOCAL_INTEGRITY_AUDIT.txt`, reported 24/24 checks) matched all three frozen JSONL hashes, the shared benchmark hash and both model-weight copies; both standalone manifests passed 5/5 checks and six export assets were byte-identical across local copies. Preserve `data/processed/anees_v1/dataset_metadata_original.json` (pre-permission snapshot) and `experiments/seq2seq/metadata_backup/dataset_metadata_original.json` (later permission snapshot) separately from active `dataset_metadata.json`. The reported notebook inventory was 105 physical cells (104 populated) for the dataset notebook and 73 physical cells (67 populated) for the locally recovered Seq2Seq notebook; the supplied earlier model notebook is a different snapshot. These local checks are recorded results, not a new execution against Hana's computer.

# 55. Post-freeze Leakage Investigation — December 8, 2026

**Status: Additional audits completed; candidate review ongoing.** Trigger: concern about cross-language translated dialogues crossing final splits. Sadek's supplied README reports training on the same Anees v1.0 baseline (548,748 training samples; 4,000-example validation subset); no independently verified hash or v1.1 dataset change is established by that README.

| Audit | Method and result |
|---|---|
| Raw identity | Four raw `*_ids.json` files contain nested per-utterance token IDs, not shared conversation IDs. Original indices are not reliable bilingual identity keys. |
| Root cause / target correction | `en_valid_7338` and `ar_valid_7339` are corresponding dialogues, both in **validation**, group `57950.0`, original ordered score 0.8542969. Earlier allegation that they crossed validation/test is withdrawn. |
| Actual JSONL verification | Reported 691,885 samples / 95,684 active conversation IDs; train 77,255, validation 9,215, test 9,214 conversations. Zero ID/group overlap or sample/manifest mismatch in implemented checks. Of 109,622 manifest records, 13,938 train IDs have no retained sample. Of 755,877 previously scored pairs with both IDs active, zero cross-final-split scores >= 0.50. This does not cover missing candidates. Target pair has 14 samples per language in validation. |
| Position-based audit | Cross-language validation/test only, original-valid index window +/-20: 178,360 candidates, 1,577 already scored, 176,783 newly scored; zero new scores >= 0.50, nine in [0.45,0.50). Embedding identity PASS; 30 score-reproduction cases, max difference 0.00000749. All nine AI-assisted reviews labeled `similar_topic`. |
| Original near-threshold audit | 10,392 old cross-split pairs in [0.45,0.50); reported 10,261 active. Six strata (split relation x same/cross-language), top five + random five each (seed 42): 60 reviewed; saved labels 52 similar_topic, 6 unrelated, 1 partial_overlap, 1 uncertain. |
| Retained sample inspection | Reported 13 samples across ORG_012 and ORG_059: ORG_012 (Super Smash Bros) shares a paraphrased initial prompt but different responses/history; ORG_059 (workplace fall) shares topic and a short phrase, but distinct circumstances. No identical complete inputs/references found in this small review; source independence not established. |
| Train–evaluation suffix audit | Reused all 237 existing embedding shards; normalized mean of last half of turn vectors, exact cosine top-5 opposite-language train neighbors per evaluation query; 92,145 unique candidates (11,250 previously scored, 80,895 new). Identity PASS; 30 reproduction cases, max difference 0.00001278. New ordered scores: 76,297 below 0.40; 2,934 in [0.40,0.45); 1,247 in [0.45,0.50); 411 in [0.50,0.60); 6 in [0.60,0.70). **417 newly retrieved risk candidates >= 0.50**, not confirmed leaks. |

Total distinct scored pairs across the original screen and the two additional disjoint-scope audits: **928,854 + 176,783 + 80,895 = 1,186,532** (original set includes inactive records). The new suffix candidates demonstrate incomplete original retrieval coverage, not a proven failure of the actual split. Ordered DP scoring is unchanged; no new neural embeddings generated. Top-k, fixed index windows, length normalization, generic phrasing, and translation noise limit coverage. Same-language independent suffix retrieval and exhaustive sample-level semantic overlap detection have not been completed.

# 56. Suffix Candidate Review — Batches 01–12

The 417 new candidates were sorted by descending ordered score, assigned `SUF_0001`–`SUF_0417`, and partitioned into 14 batches (13 x 30, final 27). Review uses raw bilingual dialogue content, not similarity alone. All 12 supplied labeled CSVs were checked in this update: 360 consecutive unique review IDs, 30 rows per batch, all original non-review fields unchanged against their supplied source CSVs; human verification remains `pending` throughout.

| Batch | Similar topic | Unrelated | Uncertain |
|---|---:|---:|---:|
| 01 | 23 | 7 | 0 |
| 02 | 23 | 6 | 1 |
| 03 | 16 | 13 | 1 |
| 04 | 21 | 9 | 0 |
| 05 | 16 | 13 | 1 |
| 06 | 22 | 6 | 2 |
| 07 | 19 | 10 | 1 |
| 08 | 16 | 13 | 1 |
| 09 | 20 | 9 | 1 |
| 10 | 18 | 11 | 1 |
| 11 | 19 | 9 | 2 |
| 12 | 21 | 8 | 1 |
| **Total** | **234** | **114** | **12** |

**Progress: 360/417 (86.33%); 57 pending (B13–14).** No reviewed suffix pair is labeled `same_conversation` or `partial_translation`; 348 are provisionally distinct and 12 uncertain. Including the nine positional and 60 original-threshold reviews, 429 pair-review records have been annotated (not necessarily independent underlying events). AI-assisted labels are provisional, not a blinded human gold standard.

| Unresolved ID | Arabic ID | English ID | Ordered score | Reason |
|---|---|---|---:|---|
| SUF_0056 | ar_train_6801 | en_valid_79 | 0.564588 | Room rental template |
| SUF_0082 | ar_train_21002 | en_valid_2566 | 0.555540 | Beach vacation |
| SUF_0142 | ar_valid_4126 | en_train_20630 | 0.539105 | Elevator incident |
| SUF_0169 | ar_valid_4270 | en_train_23828 | 0.530482 | World of Warcraft expansion |
| SUF_0171 | ar_train_16652 | en_valid_2454 | 0.530209 | Five-year relationship |
| SUF_0198 | ar_valid_4068 | en_train_11676 | 0.525555 | Jack Russell breed |
| SUF_0238 | ar_valid_3885 | en_train_17982 | 0.520063 | Ten-year relationship Q/A |
| SUF_0264 | ar_train_26493 | en_valid_2277 | 0.516281 | Friend returning after a year |
| SUF_0272 | ar_train_23029 | en_valid_3845 | 0.514571 | High-school graduation |
| SUF_0302 | ar_train_15399 | en_valid_5136 | 0.511171 | Unclear Arabic translation |
| SUF_0330 | ar_train_3956 | en_valid_1893 | 0.508464 | Garbled Arabic |
| SUF_0339 | ar_train_17982 | en_valid_3884 | 0.507702 | Reverse-language counterpart of SUF_0238 |

SUF_0238/0339 share a ten-year relationship question/answer across distinct conversations; the train dialogue abruptly switches from driving to relationship duration. The bilingual counterparts appear within their respective splits by content; the two candidate rows are linked, not two proven independent leaks. Generic shopping Q/A (SUF_0265), garbled Arabic (SUF_0211), and an apparent system message (SUF_0240) are additional sample/quality observations, not confirmed contamination. Verify actual retained context/input/response tuples, original bilingual counterparts and group IDs before any exclusion.

# 57. New Audit File Register and Current Decision

The screenshot and workflow place audit outputs **beside**, not inside, the inner project directory (`ROOT.parent`, outer `Multilingual_Dialogue_Generation/`). Preserve all existing files. Brace notation below enumerates filenames; `NN` denotes a two-digit batch number.

```text
Multilingual_Dialogue_Generation/                 # outer folder
├── LOCAL_PROJECT_INVENTORY.txt
├── LOCAL_INTEGRITY_AUDIT.txt
├── ANEES_RAW_IDENTITY_AUDIT.txt
├── ANEES_LEAKAGE_ROOT_CAUSE.txt
├── ANEES_ACTUAL_SPLIT_VERIFICATION.txt
├── ANEES_SAMPLE_LEVEL_AUDIT.txt
├── ANEES_POSITION_AUDIT/
│   ├── POSITION_AUDIT_REPORT.txt
│   ├── new_position_scores.csv
│   ├── new_high_risk_pairs.csv                   # zero risks in this audit
│   ├── NEAR_THRESHOLD_REVIEW.txt
│   ├── near_threshold_review.csv
│   └── near_threshold_review_ai_assisted.csv
├── ANEES_ORIGINAL_THRESHOLD_AUDIT/
│   ├── ORIGINAL_THRESHOLD_REVIEW.txt
│   ├── original_threshold_review.csv
│   └── original_threshold_review_ai_assisted.csv
├── ANEES_TRAIN_EVAL_AUDIT/
│   ├── TRAIN_EVAL_AUDIT_REPORT.txt
│   ├── new_suffix_scores.csv
│   ├── new_high_risk_pairs.csv
│   ├── new_near_threshold_pairs.csv
│   └── review_batches/
│       ├── suffix_master_review.csv             # original pending master
│       ├── SUFFIX_REVIEW_BATCH_NN.txt            # NN=01–14
│       ├── SUFFIX_REVIEW_BATCH_NN.csv            # NN=01–14
│       └── SUFFIX_REVIEW_BATCH_NN_ai_assisted.csv # NN=01–12 completed
└── Multilingual_Dialogue_Generation/             # inner project root
```

The master and raw batches were generated for review; do not rerun the batch writer over annotated files. The 12 annotated batches and both prior annotated threshold CSVs are available and their label counts were checked in this update. The remaining local report paths and batch-generation outputs are recorded from the previous workflow/screenshot, not all re-opened here; the local save of downloaded review files must be confirmed by Hana. No merged final master or final adjudication report has yet been created.

**Current decision:** keep Anees v1.0, all three frozen JSONLs (548,748/67,710/75,427), the 1,000-example benchmark, and the frozen Seq2Seq model unchanged. Historical validation/test metrics remain v1.0 results subject to the ongoing audit. No v1.1, data edits, exclusions, new training or post-audit re-evaluation performed. Finish B13–14, consolidate the 417 reviews without overwriting originals, inspect the 12+ unresolved/partial-overlap candidates at retained-sample level, and obtain human adjudication. If material leakage is confirmed, version the remediation, preserve group boundaries, report any post-hoc evaluation filtering, and re-evaluate all models consistently; retrain only if training data/model selection must change. A reviewed test subset must not be described as a fresh blind test. Integration, receipt confirmation, and shared cross-model evaluation remain outstanding.

**Evidence note:** This addendum supersedes the December 7 current-status statements, especially the export blocker and pending local inference. Historical sections are retained verbatim. The supplied inventory, raw identity/root-cause/position/suffix reports, review CSVs, and two model archives were inspected for this update; earlier local integrity/actual-split/sample-level outputs and runtime timings are recorded from prior reported runs, not independently rerun. AI-assisted screening and documentation do not prove exhaustive leakage absence.

---

# 58. Completion of Suffix Candidate Review — December 8, 2026

**Status: All 417 candidates reviewed; AI-assisted adjudication complete after Section 60; human verification pending.** This section supersedes the progress counts in Sections 56–57.

| Batch | Similar topic | Unrelated | Uncertain |
|---|---:|---:|---:|
| 01–12 | 234 | 114 | 12 |
| 13 | 18 | 12 | 0 |
| 14 | 22 | 4 | 1 |
| **Initial merged total** | **274** | **130** | **13** |

All 14 original/annotated CSV pairs were re-read for this update: 417 consecutive unique review IDs and 417 unique unordered conversation pairs; non-review fields match the original CSVs. The merged master exactly matches the concatenated annotated batches, and its 13 uncertain rows exactly match the separate uncertain file. These checks verify file consistency, not independent human correctness of labels. SUF_0375 is a third-floor directions/template resemblance; SUF_0377 involves different car-damage events. SUF_0410 (ordered 0.5011371374) was the last uncertain case: distinct events but similar punch/anger response.

# 59. Retained Sample-Level Adjudication (Step 10)

Local extraction verified the master/uncertain CSVs, manifest split consistency and all three original JSONL hashes. The extraction report contains 13 pairs, 26 conversations and 78 retained samples (39 train, 27 validation, 12 test), including context, input, response, target turn, group and sample IDs.

| AI-assisted label | Review IDs |
|---|---|
| similar_topic | SUF_0082, 0142, 0169, 0171, 0198, 0264, 0272 |
| template_variant | SUF_0056 |
| partial_qa_overlap | SUF_0238, 0339 |
| partial_response_overlap | SUF_0410 |
| uncertain (before source review) | SUF_0302, 0330 |

- SUF_0056: all five exchanges follow a similar rental template but price, currency, conditions, duration and meals differ; shared provenance unverified.
- SUF_0238 and SUF_0339: reciprocal bilingual instances of the same relationship-duration pattern, not independent underlying events. The validation samples `ar_valid_3885_turn_2` and `en_valid_3884_turn_2` share a near-equivalent question and ten-year answer with `en_train_17982_turn_3` and `ar_train_17982_turn_3`, respectively. Train history concerns driving, whereas validation history concerns a relationship. Both validation conversations belong to group 51976.0. Partial Q&A overlap is visible; complete contextual sample equivalence and common source are not established.
- SUF_0410: `ar_valid_2067_turn_2` and `en_train_17505_turn_2` have similar punch/anger responses, but distinct events, contexts and full questions.
- No complete conversation or contextual sample equivalence was established in these reviewed cases. This is a content-based assessment, not exhaustive semantic deduplication.

# 60. Source Resolution and Sensitivity Preparation (Step 11.1)

The two unclear Arabic cases were investigated using 21 English raw training records per case (original index +/-10). Content, rather than index proximity alone, supports the following source matches:

| Case | Likely English source counterpart | Resolution |
|---|---|---|
| SUF_0302 | en_train_15399 (blind date; train manifest) | similar_topic_with_translation_error; compared validation dialogue is a completed job interview |
| SUF_0330 | en_train_3956 (Get changed! / What for?; not retained) | unrelated_with_generic_response_overlap; compared test dialogue concerns anger at Bob |

The original adjudication CSV is preserved with its historical two uncertain labels; this later source resolution is recorded in `SOURCE_SENSITIVITY_PREPARATION.txt`, the evaluation JSON and this section. No source identity guarantee beyond the inspected content is claimed.

| Final AI-assisted suffix classification | Count |
|---|---:|
| Similar topic (including translation-error subtype) | 282 |
| Unrelated (including generic-response subtype) | 131 |
| Partial Q&A overlap | 2 |
| Template variant | 1 |
| Partial response overlap | 1 |
| Uncertain | 0 |
| Confirmed full-conversation duplication | 0 |
| **Total** | **417** |

The conservative post-hoc exclusion plan was kept unchanged after resolving both unclear translations. Six evaluation conversations (18 samples) were selected, not entire transitive groups:

| Review ID | Evaluation conversation | Split | Samples |
|---|---|---|---:|
| SUF_0056 | en_valid_79 | test | 5 |
| SUF_0238 | ar_valid_3885 | validation | 3 |
| SUF_0302 | en_valid_5136 | validation | 3 |
| SUF_0330 | en_valid_1893 | test | 1 |
| SUF_0339 | en_valid_3884 | validation | 3 |
| SUF_0410 | ar_valid_2067 | validation | 3 |

Groups 51976.0, 58559.0 and 51942.0 contain 6,908 validation, 20 test and 2 test samples respectively; full-group exclusion was not performed. The 18 IDs were verified unique and match the original plan. No selected test IDs occur in the fixed 1,000-example benchmark; its SHA-256 is unchanged. The benchmark was not regenerated or rerun. The 18 samples are 0.0126% of the original 143,137 evaluation samples; a negligible aggregate difference is plausible even if individual samples are easier. This experiment tests sensitivity to the selected exclusions, not general leakage absence.

# 61. Local CUDA Sensitivity Evaluation (Step 11.2)

The original CPU evaluation was interrupted; the completed CUDA run used RTX 2050 (4 GB), PyTorch 2.11.0+cu128, FP32, TF32 disabled, batch size 16, same frozen weights/tokenizer, and no training. English/Arabic/mixed teacher-forced forward-pass smoke tests passed. This resolves local CUDA compatibility for this evaluation workload, not the earlier standalone autoregressive Arabic generation failure. CPU remains the conservative application inference default until generation is retested.

| Split | Original samples | Filtered samples | Original loss | Filtered loss | Original PPL | Filtered PPL |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 67,710 | 67,698 | 3.5546838795 | 3.5546348250 | 34.97676135 | 34.97504562 |
| Test | 75,427 | 75,421 | 3.5667016009 | 3.5666997654 | 35.39963824 | 35.39957326 |

Delta loss (filtered minus original): validation -0.00004905454 (-0.001380%); test -0.00000183550 (-0.0000515%). Delta PPL: -0.001715727 and -0.000064976 respectively. The original Colab loss reproduced within 1e-4 (absolute differences 4.95324e-8 validation and 5.82006e-8 test). Evaluation durations: 315.859 s validation, 384.877 s test, 700.736 s total (11 min 40.7 s). Reported peak allocated GPU tensor memory 113,383,936 bytes (~108.13 MiB), not total driver/VRAM usage.

| Split / language | Original loss | Filtered loss | Original PPL | Filtered PPL | Excluded samples |
|---|---:|---:|---:|---:|---:|
| validation / en | 3.42408634 | 3.42405414 | 30.694588 | 30.693599 | 6 |
| validation / ar | 3.70049509 | 3.70043550 | 40.467335 | 40.464923 | 6 |
| test / en | 3.42938198 | 3.42936276 | 30.857566 | 30.856973 | 6 |
| test / ar | 3.71945259 | 3.71945259 | 41.241812 | 41.241812 | 0 |

Excluded-only token-weighted losses: validation 3.81207948 (214 tokens, 12 samples), test 3.59711957 (74 tokens, 6 samples). Both exceed the corresponding full-split losses. The ten-year Q&A evaluation samples have comparatively low losses (1.99896380 and 1.43368158); this is not causal evidence of memorization. Full contextual overlap was not established. Arabic test metrics are unchanged (no Arabic test exclusions).

**Independent file consistency checks for this update:** all 18 rows in the metrics CSV and 18 unique sample-loss rows were read. JSON/CSV results, counts, token totals, summed NLL, loss=NLL/tokens, PPL=exp(loss), language subtotals, original=filtered+excluded, and individual excluded IDs/metadata match the recorded plan. The supplied train/validation/test JSONLs, exclusion plan and benchmark SHA-256 hashes were recomputed and match the recorded values. GPU computation itself was not independently rerun; model hash, timing and device details are from the supplied evaluation report.

# 62. Final Artifact Register and Technical Decision

Additional files relative to the outer `Multilingual_Dialogue_Generation/` folder (preserve all prior files):

```text
ANEES_TRAIN_EVAL_AUDIT/
├── review_batches/
│   ├── SUFFIX_REVIEW_BATCH_13_ai_assisted.csv
│   ├── SUFFIX_REVIEW_BATCH_14_ai_assisted.csv
│   ├── SUFFIX_REVIEW_ALL_417_ai_assisted.csv
│   └── SUFFIX_REVIEW_UNCERTAIN.csv
└── final_adjudication/
    ├── FINAL_UNCERTAIN_SAMPLE_AUDIT.txt
    ├── FINAL_UNCERTAIN_SAMPLE_ADJUDICATION_ai_assisted.csv
    ├── SOURCE_SENSITIVITY_PREPARATION.txt
    ├── SENSITIVITY_EXCLUSION_PLAN.json
    ├── run_sensitivity_evaluation.py
    ├── run_sensitivity_evaluation_cuda.py
    ├── SENSITIVITY_EVALUATION_20261208_173028_232023.json
    ├── SENSITIVITY_METRICS_20261208_173028_232023.csv
    └── SENSITIVITY_EXCLUDED_SAMPLE_LOSSES_20261208_173028_232023.csv
```

**Technical decision:** retain Anees v1.0 (691,885 samples), frozen Seq2Seq LSTM v1.0, existing checkpoints and primary original evaluation metrics. No dataset/model edits, v1.1, retraining, or new blind test. Report the filtered scores separately as a post-hoc sensitivity check. The selected exclusions have negligible aggregate influence on Hana's model's measured token loss/PPL, but no claim is made about other models, generation metrics, unsearched pairs, or the effects of other exclusions. The 1,186,532 cumulative distinct scored pairs include original inactive records. The new suffix retrieval exposed a candidate-coverage gap in the original screening; review of the 417 candidates is complete, not exhaustive corpus leakage certification.

**Remaining:** independent human verification of AI-assisted labels and source/template provenance; team agreement on reporting and common evaluation; application integration/recipient acceptance, local multilingual autoregressive CUDA retest if needed, and unresolved general reproducibility/quality limitations documented in earlier sections. Do not label post-hoc inspected evaluation data as a new blind test. If material leakage is later confirmed, preserve v1.0, agree on versioned group-aware remediation and re-evaluation across models, and retrain only when training data/model selection requires it.

**Documentation preservation:** Sections 1–57 and their historical status statements are retained unchanged. Sections 58–62 supersede their earlier pending audit and CPU-only evaluation status, while preserving the distinction between completed technical tests and outstanding human/integration validation.

---

# 63. Training Protocol Clarification — Early Stopping and Experimental Scope

**Status: verified against the supplied original Seq2Seq notebook on December 8, 2026.** Early stopping was implemented, not omitted. Sections 37–42 describe the historical training experiments; the following makes the protocol explicit for the course report.

| Experiment | Training samples | Maximum epochs | Completed epochs | Early-stopping patience | Final development loss | Development PPL |
|---|---:|---:|---:|---|---:|---:|
| Pilot | 20,000 | 3 | 3 | None (fixed-length pilot) | 4.83011452 | 125.22530 |
| Scale | 100,000 | 6 | 6 | 2 | 4.03308751 | 56.43489 |
| Full | 548,748 | 6 | 6 | 2 | 3.58777112 | 36.15340 |

- Original notebook 03 cells 24–25 configure `PATIENCE = 2` and check `epochs_without_improvement >= PATIENCE`; original cells 33–34 configure `FULL_PATIENCE = 2` and check `full_no_improvement >= FULL_PATIENCE`. Improvements in validation loss reset the counter and update the best checkpoint; the latest checkpoint supports continuation. Neither scale nor full training terminated early: both reached their six-epoch cap while validation loss improved.
- The pilot, scale and full results above use the common 2,000-example development set. They are not the later complete-validation results. Dropout 0.2, padding-masked cross-entropy, Adam, gradient clipping and teacher-forced target inputs are documented in the historical sections. The selected model is the controlled LR continuation at 0.0003 rather than the base full checkpoint; 0.001 was the competing continuation. No hidden-size, training-batch-size, dropout or teacher-forcing-ratio sweep is claimed.
- Context ablation, data-scale comparisons and greedy/constrained greedy/constrained beam comparisons are additional experiments; they are not substitutes for a controlled architecture sweep. Frozen inference uses beam width 4, token no-repeat trigram and length penalty 0.6.
- Course brief (`NLP_Final_Project(3).pdf`, pp. 7–10) requests relevant hyperparameter experiments, appropriate regularization/early stopping, best checkpoint, loss curves, quantitative and qualitative comparison, organized notebooks, report and live demo. It does not prescribe a particular number or list of hyperparameter sweeps. Interactive application and RAG are bonus in the course brief, although allocated in the team plan. Dataset eligibility should still be confirmed with the instructor given the AI/LLM-directed wording on p. 4; owner permission is a separate issue. AI assistance must be disclosed (p. 11).

# 64. Common Inference Adapter and Integration Readiness (Steps 1.1–1.4)

The team plan (`NLP Plan(2).pdf`, pp. 3–4, 9–10) assigns Hana the dataset and complete Seq2Seq workstream. Sadek owns the scratch Transformer and RAG implementation, Toqa the pretrained Transformer, Zenab the common generation/evaluation protocol, and Basmala the integration/application. Hana supplies a working model interface, not the complete multi-model app.

## 64.1 Interface and isolation

The original frozen `models/Seq2Seq_LSTM_v1.0/inference.py` provides `generate(message, language, context=None)` returning `response`, `token_count`, `ended_with_eos`. It loads the original tokenizer, configuration and weights and verifies their integrity. The new sibling `adapter.py` provides:

```python
generate_response(text: str, language: str, context=None, **generation_options)
# Returns:
# response: str
# model_name: "Seq2Seq_LSTM_v1.0"
# generation_time_seconds: float
# token_count: int
# ended_with_eos: bool
```

Use `en` or `ar`. Context is a chronological list of strings; only the last two turns are used. Empty/whitespace messages, unsupported languages and invalid contexts are rejected by the underlying interface; unsupported decoding options raise `ValueError` in the adapter. This preserves the frozen decoding configuration. `perf_counter` measures generation time excluding the initial model import/loading. The adapter defaults `SEQ2SEQ_DEVICE` to CPU if not set; callers may explicitly configure the device before import. Local CUDA teacher-forced evaluation succeeded, but local Arabic autoregressive CUDA generation previously failed, so GPU inference is not certified.

Initial adapter creation was reported at 1,284 bytes. The first implementation imported `generate` from a generic module named `inference`. This could collide with other models in a shared Python process. Step 1.4 replaced that import with an explicit `importlib.util.spec_from_file_location` load of the adjacent `inference.py` under `_hana_seq2seq_frozen_inference`, preserving any other `sys.modules["inference"]`. The original six standalone files were not modified. The previous adapter was saved as `reports/adapter_before_isolation_20261208_180851_931188.py.bak`; the patch script would restore it if the isolation test failed.

## 64.2 Local smoke tests and results

Reported local CPU test output (December 8, 2026, `reports/SEQ2SEQ_ADAPTER_TEST_20261208_180711_323465.json`):

| Test | Generated response | Seconds | EOS | Original-inference parity |
|---|---|---:|---|---|
| English, no context: What do you usually do on weekends? | I don't know what to do. | 0.2163 | True | PASS |
| Arabic, no context: ماذا تحب أن تفعل في عطلة نهاية الأسبوع؟ | أحب الذهاب إلى السينما، وأنت؟ | 0.1353 | True | PASS |
| English, context about reading: What book would you recommend? | I love reading books. | 0.0647 | True | PASS |
| Arabic, context about reading: ما نوع الكتب الذي تنصحني بقراءته؟ | أنا أحب الخيال العلمي. | 0.0876 | True | PASS |

The four successful generation cases and six invalid-input cases (empty, whitespace, unsupported language, non-list context, non-string context element, unsupported beam-width override) produced 10/10 PASS. Mean measured generation time was 0.125975 s across these four examples, not a statistically representative latency benchmark. Exact output, token count and EOS parity were tested; this does not prove that context improves every answer or that all responses are relevant. The English weekend and book examples illustrate remaining relevance/specificity limitations.

The subsequent import-isolation test injected a foreign module named `inference`, verified that it was preserved, and reproduced the same English and Arabic no-context outputs. Reported original six-file SHA-256 comparison passed. The 10/10 test JSON belongs to the pre-isolation adapter; its adapter hash is historical, not the hash of the final modified adapter. The isolated adapter has the additional two reported parity checks, not a separately recorded full 10-case rerun. These are local reported tests, not a fresh end-to-end integration run of all three models.

**Decision:** use `models/Seq2Seq_LSTM_v1.0/adapter.py` as the common integration entry point; keep all seven model-folder files together. The original six-file export manifests/archives predate the adapter and should not be interpreted as checksumming it. A separate expanded model-only handover ZIP was proposed but not executed in this workflow; Hana chose the complete project archive instead. The actual three-model integration test and recipient acceptance remain pending.

# 65. Notebook Finalization and Reproducibility (Steps 2.1–2.3)

The local inspection recorded 105 Anees cells (one empty, one historical NameError), 73 Seq2Seq cells (six empty, no errors), and 11 Alexandria cells (no errors). The previously archived Alexandria notebook was copied to `notebooks/01_dataset_exploration.ipynb`; the old Anees notebook (20 cells, three empty) remains a historical local artifact. The original PowerShell copy command's unsupported `-NoClobber` option was replaced by a `Test-Path` guard followed by `Copy-Item`. No original experiment was deleted.

The documented versions add 64 English Markdown cells. In this consolidation, the three supplied original and edited notebooks were independently parsed and compared: all 189 original cells are identical and in order, all 389 original output objects and notebook-level metadata are unchanged, and all three edited notebooks passed `nbformat.validate`. `export_seq2seq.py` is byte-identical to its supplied original and compiles successfully. The five uploaded edited files match the five entries in `HANA_Notebooks_Documentation_Update.zip` byte-for-byte; ZIP CRC check passed. No training, dataset-writing cell or full fresh notebook execution was performed. The prior `NameError` is not erased: recovery is documented, not claimed to be freshly validated.

The following is the complete supplied `NOTEBOOKS_README.md`, merged verbatim for a self-contained cumulative record. Keep the separate copy alongside the notebooks as well.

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


---

# 66. Complete Project Archive and File-Purpose Register

## 66.1 Packaging and current delivery status

The reported local archive `C:\Users\hanaa\Downloads\HANA_COMPLETE_PROJECT_20261208_181112.zip` was created from the **outer** `Multilingual_Dialogue_Generation/` directory, retaining the inner project and sibling audit folders. The script skipped `venv`, `.venv`, `__pycache__`, `.ipynb_checkpoints` and `.git` directory components. The terminal reported 523 files, 1.644 GiB (labeled GB), ZIP CRC PASS, no virtual environment included and no original files modified. The supplied text contains 518 distinct visible `Added:` entries, five fewer than the reported total; the actual large ZIP was not uploaded, so the five unlisted entries and final archive contents cannot be certified from this log.

Hana then reported deleting only the superseded `Hana_Technical_Progress_Documentation_Full_Training_Final_Evaluation_Updated.md` and the six visible files under `old/` from the same ZIP using an archive manager. Expected post-deletion file count was 516 based on the reported 523; this is not a verified current count. Original local files remain available as historical evidence. The empty `checkpoints/` directory was omitted because the compressor writes files only; actual checkpoints are stored under `experiments/seq2seq/`. The restored Alexandria notebook, the three documented notebooks, the unchanged export script, the separate notebook guide and this cumulative README must be present in the final archive. Replacing existing notebook entries does not require creating another full archive. The updated archive has not yet been independently inspected or confirmed received by teammates.

All paths below are relative to the **inner project root** unless explicitly labeled outer. Repeated files are grouped by exact filename pattern; a range denotes every member, not merely examples. Purpose descriptions are based on the recorded pipeline, notebook guide and terminal listing, not a fresh read of every binary shard or checkpoint. Existing documents in Sections 1–62 retain detailed schemas, metrics, hashes and historical decisions.

## 66.2 Outer audit evidence (beside the inner project)

| File / path | Purpose |
|---|---|
| `LOCAL_PROJECT_INVENTORY.txt` | Recovery inventory, directory counts, artifact availability and size evidence. |
| `LOCAL_INTEGRITY_AUDIT.txt` | Historical integrity checklist and hash/ZIP comparisons; verify presence in final archive. |
| `ANEES_RAW_IDENTITY_AUDIT.txt` | Raw Arabic/English counts and distinction between token-ID arrays and shared dialogue identities. |
| `ANEES_LEAKAGE_ROOT_CAUSE.txt` | Target-pair trace, old candidate coverage, group membership and correction of the alleged validation/test overlap. |
| `ANEES_ACTUAL_SPLIT_VERIFICATION.txt` | Actual JSONL sample and conversation split checks, as distinct from manifest-only counts. |
| `ANEES_SAMPLE_LEVEL_AUDIT.txt` | Retained inputs, contexts and targets for ORG_012 and ORG_059. |
| `ANEES_POSITION_AUDIT/POSITION_AUDIT_REPORT.txt` | Independent cross-language positional candidate audit and numerical reproduction. |
| `ANEES_POSITION_AUDIT/new_position_scores.csv` | Newly scored positional pairs. |
| `ANEES_POSITION_AUDIT/new_high_risk_pairs.csv` | Above-threshold positional results (none in the recorded audit). |
| `ANEES_POSITION_AUDIT/NEAR_THRESHOLD_REVIEW.txt` | Readable text for nine near-threshold pairs. |
| `ANEES_POSITION_AUDIT/near_threshold_review.csv` | Original pending structured review rows. |
| `ANEES_POSITION_AUDIT/near_threshold_review_ai_assisted.csv` | Nine AI-assisted labels and rationales. |
| `ANEES_ORIGINAL_THRESHOLD_AUDIT/ORIGINAL_THRESHOLD_REVIEW.txt` | Readable stratified sample of original near-threshold pairs. |
| `ANEES_ORIGINAL_THRESHOLD_AUDIT/original_threshold_review.csv` | Original 60-row review table. |
| `ANEES_ORIGINAL_THRESHOLD_AUDIT/original_threshold_review_ai_assisted.csv` | AI-assisted classification of the 60 rows, not exhaustive review of the near-threshold population. |
| `ANEES_TRAIN_EVAL_AUDIT/TRAIN_EVAL_AUDIT_REPORT.txt` | Suffix candidate-search method, score distribution, coverage gap and reproduction checks. |
| `ANEES_TRAIN_EVAL_AUDIT/new_suffix_scores.csv` | 80,895 additional scored cross-language train–evaluation candidate pairs. |
| `ANEES_TRAIN_EVAL_AUDIT/new_high_risk_pairs.csv` | 417 newly retrieved candidates with ordered similarity >= 0.50; not 417 confirmed leaks. |
| `ANEES_TRAIN_EVAL_AUDIT/new_near_threshold_pairs.csv` | Additional near-threshold suffix results. |
| `ANEES_TRAIN_EVAL_AUDIT/review_batches/suffix_master_review.csv` | Original pending 417-row review master. |
| `ANEES_TRAIN_EVAL_AUDIT/review_batches/SUFFIX_REVIEW_BATCH_01.txt`–`SUFFIX_REVIEW_BATCH_14.txt` | Fourteen readable dialogue review batches (13 × 30 + 27). |
| `ANEES_TRAIN_EVAL_AUDIT/review_batches/SUFFIX_REVIEW_BATCH_01.csv`–`SUFFIX_REVIEW_BATCH_14.csv` | Original structured batch data, scores, IDs and dialogue turns. |
| `ANEES_TRAIN_EVAL_AUDIT/review_batches/SUFFIX_REVIEW_BATCH_01_ai_assisted.csv`–`SUFFIX_REVIEW_BATCH_14_ai_assisted.csv` | Individual reviewed labels/reasons, original fields preserved, human verification pending. |
| `ANEES_TRAIN_EVAL_AUDIT/review_batches/SUFFIX_REVIEW_ALL_417_ai_assisted.csv` | Concatenated initial 417-row master; historical counts 274/130/13. |
| `ANEES_TRAIN_EVAL_AUDIT/review_batches/SUFFIX_REVIEW_UNCERTAIN.csv` | Original 13 uncertain rows, retained as the input to later adjudication. |
| `ANEES_TRAIN_EVAL_AUDIT/final_adjudication/FINAL_UNCERTAIN_SAMPLE_AUDIT.txt` | Extracted 78 actual samples in 26 conversations across 13 uncertain pairs. |
| `ANEES_TRAIN_EVAL_AUDIT/final_adjudication/FINAL_UNCERTAIN_SAMPLE_ADJUDICATION_ai_assisted.csv` | Sample-level decisions before the two subsequent source resolutions. |
| `ANEES_TRAIN_EVAL_AUDIT/final_adjudication/SOURCE_SENSITIVITY_PREPARATION.txt` | Raw source-neighborhood investigation, group sizes and selected exclusions. |
| `ANEES_TRAIN_EVAL_AUDIT/final_adjudication/SENSITIVITY_EXCLUSION_PLAN.json` | Fixed 18 sample IDs, group/language metadata, benchmark overlap and frozen scope. |
| `ANEES_TRAIN_EVAL_AUDIT/final_adjudication/run_sensitivity_evaluation.py` | Original CPU evaluation script; interrupted run, not in the visible ZIP log. |
| `ANEES_TRAIN_EVAL_AUDIT/final_adjudication/run_sensitivity_evaluation_cuda.py` | Completed GPU evaluation script; original/filtered token loss and PPL in one forward-pass evaluation. |
| `ANEES_TRAIN_EVAL_AUDIT/final_adjudication/SENSITIVITY_EVALUATION_20261208_173028_232023.json` | Run configuration, hashes, timings, results and baseline reproduction. |
| `ANEES_TRAIN_EVAL_AUDIT/final_adjudication/SENSITIVITY_METRICS_20261208_173028_232023.csv` | Aggregate and per-language original/filtered/excluded metrics. |
| `ANEES_TRAIN_EVAL_AUDIT/final_adjudication/SENSITIVITY_EXCLUDED_SAMPLE_LOSSES_20261208_173028_232023.csv` | Individual loss/token counts for the 18 excluded samples. |

The original review master and initial uncertain table must remain intact; later decisions are recorded in separate files and Sections 59–60. The five named top-level reports other than `LOCAL_PROJECT_INVENTORY.txt` were documented earlier but are not visible in the supplied ZIP log; check their actual inclusion rather than assuming the count discrepancy proves they are present.

## 66.3 Dataset, notebooks, models and project-level files (inner root)

| File / path | Purpose |
|---|---|
| `requirements.txt` | Recorded project environment dependencies; CPU/CUDA wheels must match the target environment. |
| `data/raw/anees/README.md` | Original dataset repository documentation and attribution. |
| `data/raw/anees/dataset/{ar,en}/{train,valid}_utters.json` | Four original dialogue-text arrays; raw evidence for cleaning and source investigation. |
| `data/raw/anees/dataset/{ar,en}/{train,valid}_ids.json` | Four original tokenized arrays; not stable cross-language dialogue IDs. |
| `data/processed/anees_v1/train.jsonl` | Frozen 548,748 training samples. |
| `data/processed/anees_v1/validation.jsonl` | Frozen 67,710 development samples. |
| `data/processed/anees_v1/test.jsonl` | Frozen 75,427 test samples; evaluation only. |
| `data/processed/anees_v1/dataset_metadata.json` | Current version, schema, counts, hashes and reported permission status. |
| `data/processed/anees_v1/dataset_metadata_original.json` | Historical pre-permission metadata. |
| `data/processed/anees_v1/extraction_summary.csv` | Sample extraction/deduplication accounting. |
| `data/processed/anees_v1/final_sample_summary.csv` | Final split/language counts. |
| `notebooks/01_dataset_exploration.ipynb` | Alexandria candidate EDA, restored and documented for delivery. |
| `notebooks/02_anees_exploration.ipynb` | Anees dataset pipeline and recorded output evidence. |
| `notebooks/03_seq2seq_lstm_attention.ipynb` | Training, evaluation, optimization and export history. |
| `notebooks/export_seq2seq.py` | Original frozen inference export and saved prediction parity script; unchanged. |
| `notebooks/NOTEBOOKS_README.md` | Separate reproducibility and notebook reading guide, also merged into Section 65. |
| `models/Seq2Seq_LSTM_v1.0/inference.py` | Frozen architecture, tokenizer preparation, weight loading and autoregressive decoder. |
| `models/Seq2Seq_LSTM_v1.0/adapter.py` | Common interface, runtime timing and isolated import of the local model. |
| `models/Seq2Seq_LSTM_v1.0/model_weights.pt` | Frozen learned parameters (5,984,960 model parameters). |
| `models/Seq2Seq_LSTM_v1.0/tokenizer.json` | Frozen bilingual BPE tokenizer (8,000 tokens). |
| `models/Seq2Seq_LSTM_v1.0/final_selection.json` | Selected checkpoint, architecture and decoding configuration. |
| `models/Seq2Seq_LSTM_v1.0/export_manifest.json` | Original export hashes and parity metadata (predates adapter). |
| `models/Seq2Seq_LSTM_v1.0/requirements.txt` | Minimal standalone dependencies. |
| `reports/SEQ2SEQ_ADAPTER_TEST_20261208_180711_323465.json` | Pre-isolation 10-case adapter test evidence and hashes. |
| `reports/adapter_before_isolation_20261208_180851_931188.py.bak` | Backup of the first adapter before isolated-import patch. |
| `Hana_Technical_Progress_Documentation_Final_Technical_Audit_Dec08.md` | Current cumulative technical record; replace the delivery copy with this consolidated revision. |
| `HANA_Notebooks_Documentation_Update.zip` | Separate five-file documentation update; extract into `notebooks/`, rather than requiring the nested ZIP in delivery. |
| `old/` (local only) | Historical `.gitignore`, `NLP_HANA_DOCUMENTATION.txt`, `README.md`, `models/seq2seq/Seq2Seq_LSTM_v1.0.zip`, and two original exploration notebooks. Excluded from the team ZIP by Hana's request. |
| `Hana_Technical_Progress_Documentation_Full_Training_Final_Evaluation_Updated.md` | Superseded historical record; removed only from the team ZIP. |

## 66.4 Dataset pipeline intermediate evidence

Each row's filenames are relative to the directory in its first column.

| Directory | Files and purposes |
|---|---|
| `embeddings/full_dataset_v1/` | `config.json`: model, settings, fingerprint; `shard_0000.npz`–`shard_0236.npz` (237): conversation IDs, prefix/pooled vectors, turn vectors and offsets used for reuse and score audits. |
| `experiments/candidate_retrieval_v1/` | `embedding_manifest.csv`: global/shard/local index mapping; `{ar,en}_valid_to_{ar,en}_{train,valid}.npz` (eight files): retrieved candidates and scores by language and original split; `retrieval_config.json`: search settings; `unique_candidate_pairs.csv`: deduplicated candidate indices. |
| `experiments/candidate_scoring_v1/` | `scores_0000.npz`–`scores_0046.npz` (47): ordered alignment scoring chunks; `all_candidate_scores.csv`: aggregated scored pairs; `scoring_config.json`: scoring settings; `scoring_summary.csv`: score/count summary. |
| `experiments/dataset_quality_audit/` | `automated_quality_audit.csv`: per-conversation heuristic findings; `qualitative_review.csv`: original review sample; `qualitative_review_ai_assisted.csv`: recorded AI-assisted ratings; `qualitative_summary.csv`: rating counts; `quality_summary.csv`: aggregate automated checks. |
| `experiments/quality_filtering/` | `dataset_v1_manifest.csv`: filtered conversation IDs; `excluded_conversations.csv`: strong-rule exclusions; `filtering_summary.csv`: counts; `known_poor_quality_review.csv`: reviewed poor-quality cases; `provisional_quality_quarantine.csv`: additional conservative removals; `retained_conversations.csv`: retained records for recovery. |
| `experiments/leakage_mitigation_v1/` | `potential_leakage_pairs.csv`: threshold-flagged risks; `train_evaluation_risks.csv`: train/eval subset; `provisional_quarantine.csv`: training records removed conservatively; `provisional_train_manifest.csv`: remaining train records; `evaluation_group_manifest.csv`: connected-component IDs; `group_sizes.csv`: group distribution; `leakage_mitigation_summary.csv`: counts; `mitigation_config.json`: threshold and strategy. |
| `experiments/final_splitting_v1/` | `final_split_manifest.csv`: final conversation assignments and groups; `train_manifest.csv`, `validation_manifest.csv`, `test_manifest.csv`: per-split assignments; `split_config.json`: seed and grouping settings; `split_summary.csv`: counts. |
| `experiments/semantic_calibration/` | `arabic_embeddings.npy`, `english_embeddings.npy`: calibration vectors; `arabic_indices.npy`, `english_indices.npy`: raw index mappings; `calibration_pairs.csv`: selected candidate pairs; `calibration_review.csv`: review input; `calibration_labeled.csv`: assigned labels; `baseline_threshold_results.csv` and `baseline_threshold_performance.png`: prefix sweep and plot; `improved_calibration.csv`: ordered scores; `improved_matching_errors.csv`: errors; `improved_threshold_results.csv`: ordered threshold sweep; `method_comparison.csv`: calibration comparison; `candidate_retrieval_summary.csv`: retrieval counts/coverage; `independent_validation_review.csv` and `independent_validation_labeled.csv`: second review input and labels; `independent_evaluation_results.csv` and `independent_method_comparison.png`: second-set metrics and plot; `similarity_comparison.png`: similarity visualization. |

## 66.5 Seq2Seq experiment evidence

All directory names in the following table are under `experiments/seq2seq/`, except the shared benchmark row. Distinct checkpoints and logs are preserved to make prior experiments traceable.

| Directory | Files and purposes |
|---|---|
| `pilot_v1/` | `best_model.pt`: best pilot weights; `last_checkpoint.pt`: resume state; `model_config.json`: settings; `tokenizer.json`: trained shared tokenizer; `train_manifest.csv`, `validation_manifest.csv`: sampled IDs; `training_history.csv`: epoch metrics; `pilot_training_curves.png`: loss plot; `token_length_analysis.csv`, `token_length_distribution.png`, `truncation_analysis.csv`: token length/truncation evidence; `pilot_generated_responses.csv`: qualitative outputs. |
| `scale_v1/` | `best_model.pt`, `last_checkpoint.pt`: best and resume checkpoint; `model_config.json`, `tokenizer.json`: settings and vocabulary; `train_manifest.csv`, `validation_manifest.csv`: sampled IDs; `training_history.csv`: epoch metrics; `generation_comparison.csv`: comparative outputs; `pilot_vs_scale_comparison.png`: scale comparison. |
| `scale_v1/decoding_experiments/` | `decoding_comparison.csv`: strategy comparison; `decoding_detailed_results.csv`: sample-level results; `decoding_metrics.csv`: aggregated metrics. |
| `full_v1/` | `best_model.pt`, `last_checkpoint.pt`: full checkpoint and resume state; `model_config.json`, `tokenizer.json`: configuration; `training_history.csv`: six epochs; `all_experiments_comparison.csv`, `all_experiments_comparison.png`: pilot/scale/full comparison; `custom_generation_results.csv`: custom prompts; `decoding_comparison.csv`: decoder outputs/comparison; `scale_vs_full_generation.csv`: generated examples; `scale_vs_full_decoding_metrics.csv`, `scale_vs_full_decoding_metrics.png`: comparison metrics/figure. |
| `full_v1/context_ablation/` | `context_ablation_results.csv`: validation loss with/without dialogue history. |
| `tuning_v1/` | `baseline_vs_tuning.csv`: baseline comparison; `tuning_results.csv`: controlled LR results; `tuning_comparison.png`: visualization; `lr_0.0003/checkpoint.pt`, `lr_0.0010/checkpoint.pt`: competing continuation checkpoints. |
| `metadata_backup/` | `dataset_metadata_original.json`: metadata backup from before permission update. |
| `model_selection_v1/` | `full_validation_comparison.csv`: base/tuned complete validation losses; `generation_eval_samples.jsonl`: fixed validation generation prompts; `expanded_generation_results.csv`: per-response outputs; `expanded_generation_metrics.csv`: expanded metrics; `automatic_generation_metrics.csv`: automatic scores; `semantic_detailed_results.csv`, `semantic_evaluation_summary.csv`: embedding similarity; `combined_validation_metrics.csv`: consolidated model/strategy evidence. |
| `model_selection_v1/human_review/` | `blind_human_review.csv`: anonymized rating sheet; `blind_human_review_completed.csv`: completed human judgments; `private_review_mapping.csv`: restricted ID-to-model/decoder mapping; `human_evaluation_detailed.csv`: joined ratings; `human_evaluation_summary.csv`: aggregate results. The private mapping must not be disclosed to reviewers before blind rating. |
| `final_model_v1/` | `final_selection.json`: frozen model choice; `model_weights.pt`: frozen parameters; `Seq2Seq_LSTM_v1.0.zip`: original standalone export archive. |
| `final_model_v1/standalone/` | `inference.py`, `model_weights.pt`, `tokenizer.json`, `final_selection.json`, `requirements.txt`, `export_manifest.json`: original six-file portable export (not the later adapter-enabled model folder). |
| `final_model_v1/export_verification/` | `cpu_gpu_portability.csv`: reported device comparison; `saved_prediction_parity.csv`: saved test-prediction regression checks. |
| `final_model_v1/test_evaluation/` | `final_test_metrics.json`, `final_test_metrics.csv`: original complete test token loss/PPL; `test_generated_responses.csv`: fixed benchmark predictions; `test_generation_detailed_results.csv`: individual generation metrics; `final_test_generation_metrics.csv`: language/aggregate generation metrics. |
| `experiments/shared_test_evaluation/` (relative to inner root) | `test_generation_benchmark.jsonl`: fixed 1,000-example balanced shared benchmark (500 English/500 Arabic); references restricted to evaluation, never model tuning or RAG. |

## 66.6 Existing figures and pending presentation outputs

Local inspection listed nine saved PNG figures: three semantic-calibration figures, `all_experiments_comparison.png`, `scale_vs_full_decoding_metrics.png`, `pilot_training_curves.png`, `token_length_distribution.png`, `pilot_vs_scale_comparison.png`, and `tuning_comparison.png`. There are also 14 saved plot outputs across the three primary notebooks (2 Alexandria, 6 Anees, 6 Seq2Seq). The three original training-history CSVs contain 3, 6 and 6 epochs respectively. Final report-ready EDA plots, all-run training/validation loss and PPL figures, architecture/attention diagrams and final evaluation visuals have not yet been produced in this finalization stage. Generate them from the actual saved histories and metrics, not new training or invented numbers.

# 67. Current Hana Progress, Audit Conclusion and Remaining Deliverables

## 67.1 Current state as of December 8, 2026

| Workstream | Status and evidence |
|---|---|
| Dataset selection, EDA, preprocessing and versioned splits | Completed technically; original frozen files retained. |
| Permission and eligibility | Academic use, training and internal sharing reported permitted; public redistribution not confirmed. Instructor clarification of dataset eligibility still advisable. |
| Seq2Seq architecture, tokenizer, pilot/scale/full training | Completed; frozen 5,984,960-parameter model, 8,000-token BPE, original checkpoints. |
| Regularization and early stopping | Dropout 0.2; scale/full early-stopping patience 2, both completed six epochs. |
| Hyperparameter optimization and context/decoding comparisons | Completed within selected LR and generation settings; not an exhaustive sweep. |
| Automatic and human generation evaluation | Completed for Hana's model; human relevance/coherence limitations remain. |
| Post-freeze leakage investigation | Technical targeted audit complete; independent human leakage verification pending. |
| CUDA sensitivity and baseline reproduction | PASS reported for all 143,137 eval samples; no changes to data/weights. |
| Standalone inference and common adapter | Local CPU smoke tests and import-isolation checks reported PASS. |
| Notebook organization and reading guide | Complete documentation-only update, format and original-cell checks PASS; full replay not performed. |
| Full project archive | Original ZIP creation and user-requested deletion reported; final insertion of updated files and exact final ZIP contents/recipient acceptance remain to be verified. |
| Final report, figures, slides, live demo, individual discussion | Remaining. |
| Shared three-model evaluation / integration | Team dependencies; Zenab and Basmala own comparison and integration, with Hana providing model support. |

## 67.2 Leakage problem and final decision — concise defense summary

The original issue was that Arabic translations and English source conversations do not have a trustworthy common positional ID. Exact same-language duplicates were removed first; content-based multilingual retrieval and ordered turn alignment then identified risks, quarantined training records, grouped evaluation candidates before splitting and removed exact normalized sample overlaps. The later allegation about `en_valid_7338`/`ar_valid_7339` crossing validation/test was corrected: the reported actual assignments are both validation, group 57950.0. The follow-up checks covered actual retained JSONL samples, positional cross-language validation/test candidates, a stratified near-threshold review and suffix-based train/evaluation retrieval. The suffix method exposed a **real retrieval coverage limitation**: 417 previously unscored >=0.50 candidates, not 417 proven leaks. The cumulative scored-pair count is 1,186,532 including inactive historical records.

Initial review counts were 274 similar-topic, 130 unrelated, 13 uncertain. Retained-sample review and two likely source counterparts resolved the 13 to 8 similar-topic, 1 unrelated, 2 partial Q&A overlaps, 1 template variant and 1 partial-response overlap. Final consolidated AI-assisted counts are 282 similar-topic, 131 unrelated, 2 partial Q&A, 1 template, 1 partial response, 0 unresolved under the current labeling and 0 confirmed complete conversation duplicates. The two ten-year Q&A rows are linked bilingual instances, not independent proven leaks. Partial semantic overlap is real, but full contextual equivalence and common provenance are unestablished. Neither retrieval coverage nor labels establish exhaustive absence of leakage. Translation quality, generic responses, source uncertainty, transitive group size and candidate-screening recall remain limitations.

The conservative post-hoc test retained training unchanged, excluded only 12 validation and six test samples from metric aggregation (not the physical files), and found no overlap with the fixed shared generation benchmark. Token loss changed by -0.00004905454 (validation) and -0.00000183550 (test); original Colab losses were reproduced within 1e-4. This supports retaining v1.0 and the frozen Seq2Seq for Hana's model; it does not certify other models, new blind-test status, all potential pairs or generation-score robustness. Preserve primary original metrics and report sensitivity separately. If later human verification confirms material contamination, agree on versioned remediation, group-safe evaluation and comparable cross-model reporting before retraining.

## 67.3 Direct consolidation checks and evidence boundary

For this README merge, all 14 uploaded original and reviewed suffix CSV pairs were actually reopened: non-review fields match, the concatenation equals the uploaded 417-row master, all 417 review IDs and unordered conversation pairs are unique, and the uncertain subset matches its 13-row file. Recomputed hashes of the supplied train/validation/test JSONLs, benchmark and exclusion plan match the historical values. Notebook preservation and archive equality were also checked directly (Section 65). The full project ZIP, current local adapter source/test JSON and local GPU computation were not independently rerun or re-opened for this merge; their status is based on Hana's terminal outputs. All old README statements are retained as a historical record, not newly asserted or silently revised.

## 67.4 Final action sequence

1. Add the three documented notebooks, unchanged export script, separate `NOTEBOOKS_README.md`, and this updated cumulative technical README to the existing archive at their correct inner-root locations. Verify contents, CRC and required frozen hashes; preserve the sibling audit folders. Review private mapping, held-out data and any credentials before sharing; share internally only under the reported permissions.
2. Prepare report-ready dataset and training/evaluation figures from the existing artifacts and document a reproducible reading/run path. Test the intended demo environment without modifying the frozen artifacts.
3. Supply Hana's academic report sections: dataset selection/limitations, preprocessing and leakage mitigation, split and tokenizer rationale, Seq2Seq/attention architecture, teacher forcing, early stopping, experiments, evaluation, error analysis and sensitivity results. Add architecture diagrams, quantitative tables and qualitative examples.
4. Prepare slides and bilingual live demo, including context and known failure examples; rehearse the individual discussion. Help Zenab/Basmala with the common inference interface; collect their actual integration/comparison results without assuming success.
5. Arrange independent human verification of AI-assisted leakage/quality decisions, preserve the adjudication trail, and disclose AI-assisted coding, annotation, analysis and writing in accordance with the course brief. Hana remains responsible for reviewing, understanding and defending all submitted material.

**Current decision:** no additional full training, dataset v1.1, frozen weight modification or blind-test claim is justified by the present findings. Continue with final figures and deliverable preparation. This is Hana's cumulative progress record, not a completed team submission.

---

# 68. Step 3 — Final Visualizations and Architecture Diagrams

**Status:** Completed as report-ready artifacts; Hana confirmed adding the visualization folder. Final large ZIP contents have not been independently checked.

## 68.1 Scope and scientific evidence

The visualization add-on `HANA_Step3_Final_Visualizations_and_Diagrams.zip` contains 68 files: 18 charts in PNG and SVG (36 files), three diagrams in PNG, SVG and editable Graphviz DOT (9 files), 20 source-data CSVs, the figure generation script, figure guide and SHA-256 manifest. The figures use existing saved metrics and recorded audits rather than another training run. The common 2,000-example development set, complete validation set, held-out test loss, 1,000-prompt generation benchmark and post-hoc sensitivity results are explicitly separated. Training scale comparisons vary both sample budget and epoch count; the controlled learning-rate experiment is a separate comparison. Displayed notebook values may be rounded to four decimal places; use the original CSVs for full precision.

The Step 3 guide records direct streaming of frozen JSONL records and matching hashes for all three splits (see Sections 25 and 67). The present documentation update directly inspected the produced archive and aggregate CSVs; it did not repeat the JSONL scan or model evaluation.

| Split | Arabic | English | Total |
|---|---:|---:|---:|
| Train | 271,421 | 277,327 | 548,748 |
| Validation | 33,567 | 34,143 | 67,710 |
| Test | 37,434 | 37,993 | 75,427 |
| Total | 342,422 | 349,463 | 691,885 |

| Split | 0 preceding turns | 1 preceding turn | 2 preceding turns |
|---|---:|---:|---:|
| Train | 73,613 | 75,612 | 399,523 |
| Validation | 9,163 | 9,157 | 49,390 |
| Test | 9,158 | 9,075 | 57,194 |

History counts exclude the current input turn. They describe retained dataset samples, not the number of tokens or unique conversations.

## 68.2 Complete figure index

All chart stems below are relative to `reports/final_visualizations/figures/`; each has `.png` and `.svg` versions.

| Figure stem | Purpose / evidence |
|---|---|
| `01_split_language_distribution` | Final split counts and English/Arabic distribution, from `final_sample_summary.csv`. |
| `02_conversation_retention` | Raw 123,796 → cleaned 121,682 → quality-filtered 120,956 → final manifest 109,622 → active 95,684 conversations. Last transition reflects sample retention, not a separate conversation filter. |
| `03_history_length_distribution` | Actual preceding-turn counts from frozen JSONLs, saved in `history_length_counts.csv`. |
| `04_quality_flags` | Overlapping heuristic quality flags in cleaned training records. |
| `05_semantic_screening` | Prefix vs ordered DP on the 120-pair additional query set; AI-assisted labels, not independently blinded accuracy or exhaustive recall. |
| `06_suffix_adjudication` | Final 417-candidate classifications (282 similar topic, 131 unrelated, 2 partial Q&A, 1 template, 1 partial response). Not counts of confirmed leakage. |
| `07_pilot_loss_curves` | Three-epoch pilot training and development loss. |
| `07_scale_loss_curves` | Six-epoch scale training and development loss, patience 2. |
| `07_full_loss_curves` | Six-epoch full training and development loss, patience 2. |
| `08_scale_comparison` | Common development-set perplexity across pilot, scale and full runs (125.2253, 56.4349, 36.1534). |
| `09_learning_rate` | Controlled one-epoch 100K-sample continuations comparing 0.001 and 0.0003. |
| `10_context_ablation` | Matched 1,714 development examples: loss 3.6080 with history vs 3.6964 without history. |
| `11_full_validation_test` | Complete validation/test perplexity, overall and by language. |
| `12_decoding_repetition` | Tuned checkpoint's repeated word-trigram rate by decoder and language. |
| `13_decoding_latency` | Tuned checkpoint's measured generation latency by decoder and language. |
| `14_human_review` | Constrained-beam relevance, fluency and coherence means; one blind reviewer, descriptive scores. |
| `15_test_generation_lexical` | BLEU, ROUGE-L and chrF for the fixed 1,000-prompt shared benchmark, 500 per language. |
| `16_sensitivity_loss_delta` | Post-hoc validation/test loss changes after conservative exclusion of 12 and six samples; plotted delta scaled by 100,000. |

## 68.3 Architecture diagrams

All three diagrams are under `reports/final_visualizations/diagrams/`, each with PNG (report/slides), SVG (vector output) and DOT (editable Graphviz source).

| Stem | Purpose |
|---|---|
| `01_dataset_pipeline` | Raw Anees, normalization, exact duplicate removal, quality filtering, multilingual candidate retrieval and ordered matching, group-aware splitting, sample extraction and deduplication, freeze, and later leakage audit. |
| `02_seq2seq_architecture` | Shared 8,000-token byte-level BPE, 128-dimensional embedding, BiLSTM encoder (128 per direction), hidden and cell bridges to 256-dimensional decoder, masked additive attention (128-dimensional scoring projection), vocabulary projection, teacher-forced training, and constrained autoregressive decoding. |
| `03_inference_integration` | Common adapter, isolated local inference import, frozen model assets, response contract and pending team application integration. Does not claim completed three-model deployment. |

## 68.4 Source-data and reproducibility file register

All paths in this subsection are relative to `reports/final_visualizations/`.

| File | Purpose |
|---|---|
| `source_data/raw_eda.csv` | Raw conversation and turn statistics. |
| `source_data/conversation_pipeline.csv` | Conversation retention counts at recorded stages. |
| `source_data/extraction_summary.csv` | Sample extraction/deduplication summary. |
| `source_data/final_sample_summary.csv` | Final language/split counts. |
| `source_data/history_length_counts.csv` | Actual history-length counts by split/language. |
| `source_data/quality_summary.csv` | Heuristic quality flags and related counts. |
| `source_data/semantic_calibration.csv` | Semantic matching comparison results. |
| `source_data/suffix_final_counts.csv` | Final AI-assisted suffix adjudication category counts. |
| `source_data/pilot_history.csv` | Pilot epoch-level saved loss/PPL history. |
| `source_data/scale_history.csv` | Scale epoch-level saved loss/PPL history. |
| `source_data/full_history.csv` | Full epoch-level saved loss/PPL history. |
| `source_data/scale_comparison.csv` | Common development-set training-scale comparison. |
| `source_data/learning_rate.csv` | Controlled LR continuation comparison. |
| `source_data/context_ablation.csv` | Matched development context/no-context loss. |
| `source_data/full_validation.csv` | Complete validation comparison. |
| `source_data/validation_generation.csv` | Validation decoder metrics. |
| `source_data/human_review.csv` | Aggregated blind human scores. |
| `source_data/test_loss.csv` | Complete held-out token loss/perplexity. |
| `source_data/test_generation.csv` | Fixed test benchmark generation metrics. |
| `source_data/SENSITIVITY_METRICS_20261208_173028_232023.csv` | Original and post-hoc aggregate loss/PPL at source precision. |
| `generate_figures.py` | Regenerates figures from included aggregate CSVs; optional Graphviz rerendering of DOT files. No training or dataset/model writes. |
| `FIGURES_README.md` | Figure index, provenance, captions, interpretation, regeneration instructions and limitations. |
| `SHA256_MANIFEST.json` | Integrity hashes of the other 67 files in the add-on. |

The preview `hana_figures_preview.jpg` is a convenience image, not a required project artifact. The three separately offered diagram PNGs are duplicates of the files already inside the add-on; do not add duplicate copies. Keep the existing nine historical PNGs and saved notebook plots separately.

Regeneration from the inner project root, in a compatible environment with pandas, NumPy and Matplotlib (Graphviz `dot` optional for diagrams):

```powershell
python -B reports/final_visualizations/generate_figures.py
```

No regeneration is required for handover. Preserve the original delivered hash manifest if regenerating in a scratch copy; a rerender can produce different bytes. Use the original saved result artifacts as numerical authority. Direct checks during this README update: ZIP CRC PASS, all 67 listed SHA-256 values match the ZIP contents, and all 21 PNGs pass image-format verification. These checks are on the supplied add-on, not the final large project ZIP on Hana's computer.

# 69. Step 4 — Hana's Academic Report Contribution

**Status:** English editable Word contribution prepared; team-wide report assembly and review pending.

`reports/Hana_Academic_Report_Contribution.docx` documents Hana's dataset and Seq2Seq workstream in the structure required by the course's Option 2 report. It was delivered as a 12-page rendered draft with 11 embedded figures. The current merge verified the DOCX package CRC and 11 embedded media files; pagination is the previously reported rendering result, not a fresh rendering in this merge.

| Report section | Hana's contribution |
|---|---|
| 1. Introduction | Same-language multilingual dialogue generation task, shared dataset ownership and traditional model contribution. |
| 2. Dataset description | Alexandria/Anees comparison, raw and final statistics, quality and translation limitations, reported data-use permission. |
| 3. Data preprocessing | Normalization, exact duplicates, semantic screening, group-aware splits, sample extraction, post-freeze leakage audit and sensitivity analysis. |
| 4. Model architecture | Byte-level BPE, bidirectional LSTM, hidden/cell bridges, unidirectional decoder, masked additive attention and vocabulary projection. |
| 5. Model training and optimization | Adam, teacher forcing, dropout, clipping, pilot/scale/full histories, best checkpoints, early stopping (patience 2, not triggered in six epochs), LR continuations, context and decoding comparisons. |
| 6. Model evaluation | Development, full validation, held-out loss/PPL, shared generation metrics, blind human evaluation, examples, qualitative limitations. |
| 7. Model comparison and integration | Common benchmark protocol, Hana's measured results, frozen adapter; other models' actual comparable results remain for team assembly. |
| 8. Conclusion and reproducibility | Findings, limitations, retained frozen artifacts, replay instructions, remaining work, AI assistance declaration and references/evidence. |

The report is a contribution, not the final report for all three architectures. Cross-model results, shared comparison, application and RAG extensions must be supplied by their actual owners; avoid inventing metrics or ranking models solely by PPL when vocabularies/objectives differ. The report retains the original test metrics as primary and the post-hoc sensitivity analysis as supplemental. The instructor's dataset eligibility clarification, independent human leakage review and final team integration are not established by preparing this document. Hana should review and understand the AI-assisted report before submission. The cumulative README remains the detailed technical record; the report is a structured academic synthesis, not a replacement for the underlying evidence.

# 70. Step 5 — Presentation, Live Demo and Current Handover Status

## 70.1 Presentation deliverables and file purposes

**Status:** Presentation materials prepared; predefined live inference demonstrated locally; complete interactive custom response and formal team demo pending.

`HANA_Step5_Presentation_and_Live_Demo.zip` contains exactly the following three files, to be placed in `reports/presentation/`:

| File | Purpose |
|---|---|
| `Hana_Presentation_Contribution.pptx` | Seven editable English slides with speaker notes, to merge into the team presentation. |
| `demo_seq2seq.py` | Read-only CPU live generation through the existing isolated common adapter, four fixed demonstration cases, and optional interactive input. |
| `PRESENTATION_AND_DEMO_GUIDE.md` | Placement, execution and troubleshooting instructions, rehearsal checklist, 18 discussion questions/answers, source evidence and known limitations. |

The seven slides cover contribution overview, dataset selection/distribution, leakage/sensitivity, Seq2Seq architecture, training/early stopping/optimization, evaluation/limitations, and live demo/integration readiness. The guide suggests 3–4 minutes for Hana's contribution as a flexible team-planning estimate, not a course-imposed duration. The deck is not a completed team presentation. This merge directly verified ZIP integrity, the seven slide XML parts and seven notes XML parts, and Python syntax of the demo script. Previously reported layout rendering and synthetic-adapter testing are historical checks. The actual local run below supersedes the guide's earlier pending-demo status within its tested scope.

## 70.2 Live inference execution

From the inner Windows project root with the existing compatible environment active:

```powershell
$env:PYTHONUTF8 = "1"
python -B reports/presentation/demo_seq2seq.py
python -B reports/presentation/demo_seq2seq.py --interactive
```

The script resolves `models/Seq2Seq_LSTM_v1.0/adapter.py` relative to its project root, sets `SEQ2SEQ_DEVICE=cpu`, loads the adapter once per process using a unique module name, and invokes `generate_response(message, language, context=context)`. It checks that the returned dictionary contains `response`, `model_name`, `generation_time_seconds`, `token_count` and `ended_with_eos`. In interactive mode it accepts `en` or `ar`, nonempty input text and up to two prior turns in chronological order. An empty prior-turn input ends history collection; `q` at the language prompt exits. No training, export, raw/processed dataset reads or model writes are requested by the script. It uses generated replies rather than a list of prewritten answers. The original frozen weight/tokenizer checks remain in the inference module.

## 70.3 Actual local demo output — December 8, 2026

**Evidence:** Hana's supplied PowerShell transcript for the normal and `--interactive` runs, both using CPU and reporting `Seq2Seq_LSTM_v1.0`. The four predefined cases ran twice, yielding eight successful calls. The first four cases of each run are identical in input, context, response, token count and EOS status; timing differs. These are smoke-test demonstrations, not a new quality benchmark. Times below are converted from the adapter's measured seconds to milliseconds; initial model loading is excluded.

| Case | Input | Context (oldest first) | Actual response (both runs) | Tokens | EOS | Run 1 (ms) | Run 2 (ms) |
|---|---|---|---|---:|---|---:|---:|
| English | What do you usually do on weekends? | Empty | I don't know what to do. | 8 | true | 186.0075 | 225.4542 |
| Arabic | ماذا تحب أن تفعل في عطلة نهاية الأسبوع؟ | Empty | أحب الذهاب إلى السينما، وأنت؟ | 8 | true | 192.4417 | 236.1073 |
| English with context | What book would you recommend? | I enjoy reading books. / I especially like science fiction. | I like to read books. | 6 | true | 72.9028 | 120.8833 |
| Arabic with context | ما نوع الكتب الذي تنصحني بقراءته؟ | أنا أحب القراءة. / أحب كتب الخيال العلمي. | لقد قرأت كتاباً عن الخيال العلمي | 9 | true | 94.8131 | 105.2502 |

| Metric | Result |
|---|---:|
| Fixed cases successfully completed | 8/8 calls (4 unique cases) |
| Exact response/token/EOS agreement between runs | 4/4 paired cases |
| Nonempty responses | 8/8 |
| EOS completion | 8/8 (100%) |
| Mean generation latency, run 1 | 136.541275 ms |
| Mean generation latency, run 2 | 171.923750 ms |
| Mean latency across all eight calls | 154.232513 ms |

All observed replies are in the requested language. The English no-context answer is generic and does not directly answer the question; the English context case stays on books but fails to recommend one. The Arabic no-context case is relevant and conversational; the Arabic context case retains the science-fiction topic but does not give a direct recommendation. These observations illustrate the known contextual relevance limitation rather than establishing quality improvement from context on these prompts. Do not compare these eight local CPU timings directly to the 1,000-example historical generation benchmark or treat repeated cases as independent evaluation examples.

The interactive session reached `Language (en/ar, or q to quit): en`, accepted `Message: i did study what about you`, and waited at `Prior turn 1 (oldest first, Enter to finish):`. This is expected input collection, not a crash. A completed custom generation and clean exit have not yet been shown in the supplied transcript. Record the actual subsequent response if tested; do not invent one. No additional inference or training was executed during this README merge.

## 70.4 Consolidated project placement and remaining actions

The following additions supplement the earlier full inventory in Section 66; existing data, experiments, checkpoints, audits and notebooks must remain intact.

```text
Multilingual_Dialogue_Generation/  (inner project root)
  HANA_README_FINAL.md            (latest cumulative master README)
  notebooks/NOTEBOOKS_README.md    (separate operational guide)
  models/Seq2Seq_LSTM_v1.0/        (frozen assets + isolated adapter)
  reports/
    final_visualizations/
      figures/                    (18 PNG + 18 SVG)
      diagrams/                   (3 PNG + 3 SVG + 3 DOT)
      source_data/                (20 CSVs)
      generate_figures.py
      FIGURES_README.md
      SHA256_MANIFEST.json
    Hana_Academic_Report_Contribution.docx
    presentation/
      Hana_Presentation_Contribution.pptx
      demo_seq2seq.py
      PRESENTATION_AND_DEMO_GUIDE.md
    ... existing adapter test and audit evidence ...
```

Retain the existing sibling audit folders outside the inner root in the overall delivery archive. `checkpoints/` was reported empty; actual checkpoints are in `experiments/seq2seq/`. The virtual environment, caches, `old/` and superseded cumulative README versions are excluded from the team delivery as previously requested, not necessarily deleted from personal backups. Keep separate dataset, notebook and model-specific README files because they have distinct operational purposes.

| Workstream | Current status |
|---|---|
| Shared dataset engineering and frozen splits | Complete within recorded scope. |
| Seq2Seq implementation, training and optimization | Complete within selected experiment scope; no retraining planned. |
| Leakage and sensitivity analysis | Targeted technical audit complete; 417 reviewed candidates, post-hoc loss differences small; not proof of zero leakage. |
| Standalone model, adapter and import isolation | Local smoke tests and isolated-import checks passed as previously recorded. |
| Notebook organization and reproducibility instructions | Documentation complete; original cells/outputs retained, full replay not performed. |
| Final dataset visualizations | Prepared; folder addition confirmed by Hana. |
| Training and evaluation figures | Prepared from recorded source results. |
| Architecture diagrams | Three prepared with editable DOT sources. |
| Academic report | Hana's contribution prepared; team-wide report/comparison pending. |
| Presentation | Seven-slide contribution and discussion guide prepared; formal team presentation pending. |
| Live demo | Four fixed cases twice on real local CPU inference; interactive custom response verification pending. |
| Final cumulative README | This Step 6 append-only update complete through Section 70. |
| Independent human leakage verification | Pending; distinct from previously completed blind human generation evaluation. |
| Team comparison and integration | Pending actual common-benchmark results and application integration verification. |
| Final archive verification and handover | Pending final inventory, CRC, hash and extracted-package checks, permission/privacy review and recipient receipt. |

Next: finish custom-input demonstration if desired, arrange independent human verification of AI-assisted leakage/quality labels, and verify the final existing large archive against required files and hashes. Confirm instructor dataset eligibility if still unclear. Share internally under the reported permission, with restricted held-out references and private human-review mappings handled appropriately; no public redistribution permission is asserted. Coordinate actual three-model results and integration with teammates. The current evidence supports keeping Anees v1.0 and frozen Seq2Seq v1.0 unchanged; no further training or dataset edits were performed for Steps 3–6.

**Preservation and evidence note:** This update inserts a new dated status at the top and appends Sections 68–70; every byte of the supplied original README, including earlier historical statements and Sections 1–67, is retained. Direct checks in this merge concern the supplied documentation and add-on archives; local execution findings come from Hana's terminal transcript. AI-assisted charts, diagrams, report, slide preparation and README writing must be disclosed and reviewed by Hana. No independent human leakage decision, new benchmark run, actual large archive verification, or completed team integration is claimed.

---

# 71. Targeted Independent Human Leakage Review — Step 7

**Status:** Supplied 40-case review completed; comparison and conservative sample-level follow-up completed. Reviewer identity, unaided execution and actual blindness are reported/expected by the protocol, not independently authenticated here. This is separate from the 144-response blind generation-quality review in Section 43 and does not establish exhaustive leakage removal.

## 71.1 Review design and evidence

The reviewer package selected all 13 initially uncertain suffix pairs, 15 randomly selected initial `similar_topic` pairs and 12 randomly selected initial `unrelated` pairs from the 417-candidate master, using seed 20261208. The selected pairs were shuffled and assigned `BLIND_001`–`BLIND_040`; previous labels, similarity scores, split identities and original IDs were withheld from the reviewer package. The private mapping and selection protocol must be kept separate from the reviewer-facing data until review completion. The sampling design deliberately overrepresents uncertain cases and must not be used to estimate population leakage prevalence.

The supplied `REVIEWED.txt` contains 40 unique completed rows with reasons, confidence and matching-turn references where supplied. The preserved CSV and joined analysis are in `ANEES_TRAIN_EVAL_AUDIT/independent_human_review/analysis/`. No human label has been overwritten to force agreement with the earlier AI-assisted decisions.

| Human label | Count |
|---|---:|
| similar_topic | 20 |
| unrelated | 13 |
| full_conversation_equivalent | 4 |
| partial_qa_overlap | 2 |
| template_variant | 1 |
| partial_response_overlap | 0 |
| uncertain | 0 |
| **Total** | **40** |

Confidence: 39 high, 1 medium. Confidence is self-reported, not independent validation of label accuracy.

| Comparison | Exact matches | Observed agreement | Cohen's kappa |
|---|---:|---:|---:|
| Initial AI labels | 22/40 | 55% | 0.3706293706 |
| Later AI adjudication | 28/40 | 70% | 0.5195195195 |
| Harmonized later AI labels | 30/40 | 75% | 0.5859213251 |

Harmonization maps documented subtype labels to the base review taxonomy; it is reported separately from literal agreement. Cohen's kappa adjusts observed agreement for chance agreement calculated from label marginals. It is not accuracy against gold labels. The three confusion matrices and joined review CSV preserve the actual disagreement patterns. A second independent bilingual reviewer and adjudication of disagreements would strengthen this evidence.

## 71.2 Four disputed full-equivalence ratings

| Blind ID | Original review ID | Human label | Follow-up observation | Evaluation conversation |
|---|---|---|---|---|
| BLIND_011 | SUF_0142 | full_conversation_equivalent | Strong elevator-incident near-paraphrase candidate; opening and incident details differ | ar_valid_4126 (validation) |
| BLIND_014 | SUF_0169 | full_conversation_equivalent | Shared World of Warcraft expansion and dialogue structure; timing and additional details differ | ar_valid_4270 (test) |
| BLIND_021 | SUF_0171 | full_conversation_equivalent | Shared wife appreciation and duration Q&A; differences in relationship framing, reasons and ending | en_valid_2454 (test) |
| BLIND_031 | SUF_0272 | full_conversation_equivalent | Shared graduation/college topic; questions and scholarship/subject details differ; medium human confidence | en_valid_3845 (validation) |

The human full-equivalence judgments are important counterevidence to the previous AI-assisted classification. Full equivalence remains disputed, not disproved by the follow-up. The prior statement that no full-conversation duplicate had been established applies to the earlier AI-assisted review only. The 24 actual retained samples associated with these four pairs were inspected in the follow-up (12 training, 12 evaluation); all 12 additional evaluation samples were conservatively included in the extended exclusion plan, regardless of whether the four pairs ultimately meet a strict full-equivalence definition. No training samples were removed and no dataset was regenerated.

# 72. Extended Human-Review Sensitivity Evaluation — Completed

**Evidence:** Hana's December 8 PowerShell transcript; completed local run `SENSITIVITY_EVALUATION_20261208_201550_674170`. The associated machine-readable JSON and CSV files are reported written locally; they have not been separately uploaded or inspected in this documentation update. The fixed exclusion plan and review analysis files were inspected. The original primary evaluation results remain unchanged.

## 72.1 Configuration and execution

```powershell
$env:PYTHONUTF8 = "1"
python -B ..\ANEES_TRAIN_EVAL_AUDIT\independent_human_review\analysis\run_human_review_sensitivity_cuda.py
```

The existing compatible virtual environment was active, with the inner `Multilingual_Dialogue_Generation` project as the working directory. The script validated the plan, benchmark and frozen weights. It ran on NVIDIA GeForce RTX 2050, batch 16, FP32, with 3.23 GiB free out of 4.00 GiB total GPU memory. English, Arabic and mixed-language CUDA forward-pass smoke tests passed. Validation and test JSONL SHA-256 checks passed at execution; all three frozen dataset hashes were also checked during plan preparation. The original and filtered token-loss aggregates were computed in the same evaluation, not from a retrained or newly selected model.

| Split | Full samples | Previous exclusions | Additional exclusions | Combined exclusions | Sensitivity samples |
|---|---:|---:|---:|---:|---:|
| Validation | 67,710 | 12 | 6 | 18 | 67,692 |
| Test | 75,427 | 6 | 6 | 12 | 75,415 |
| Total | 143,137 | 18 | 12 | 30 | 143,107 |

The fixed 1,000-example generation benchmark has zero overlap with these exclusions according to the checked plan; generation metrics were not rerun. The scope is targeted evaluation exclusions, not entire evaluation groups, and the analysis is post-hoc.

## 72.2 Recorded numerical results

| Metric | Original | Sensitivity | Delta (sensitivity minus original) |
|---|---:|---:|---:|
| Validation token loss | 3.5546838795323827 | 3.5546570995479634 | -0.00002677998441935614 |
| Validation perplexity | 34.97676134970432 | 34.975824685122326 | -0.0009366645819923747 |
| Test token loss | 3.566701600904259 | 3.566733777056753 | +0.00003217615249395678 |
| Test perplexity | 35.39963824091282 | 35.400777283395996 | +0.001139042483174535 |

| Reproduction check | Validation | Test |
|---|---:|---:|
| Previous Colab loss | 3.55468383 | 3.566701542703676 |
| Absolute baseline difference | 4.953238263993853e-08 | 5.820058301964082e-08 |
| Reproduction within 1e-4 | PASS | PASS |
| Evaluation elapsed seconds | 51.088269600000785 | 53.36865260000195 |

Combined recorded split evaluation time: 104.45692220000274 seconds (excluding other startup work). The relative changes in token loss are approximately -0.000753% (validation) and +0.000902% (test). These differences are negligible in practical magnitude for these aggregate metrics. Test loss increases slightly after exclusions; do not describe both changes as improvements.

The run finished with `SENSITIVITY EVALUATION: COMPLETE`, `Baseline reproduction: PASS`, `Dataset/model modifications: NONE | Retraining: NO`. It supports retaining the original Anees v1.0 and frozen Seq2Seq v1.0 for the current internal comparison. It does not establish that the disputed pairs are nonduplicates, rule out unobserved leakage, validate the entire dataset, or imply robustness for the other two models. No significance test or population-wide leakage estimate is claimed. Preserve original primary validation and held-out test scores alongside both post-hoc sensitivity analyses.

## 72.3 Evidence and file placement

Retain the original reviewer submission, blind reviewer package, private mapping/protocol and all original audit artifacts. Under the sibling `ANEES_TRAIN_EVAL_AUDIT/independent_human_review/analysis/` directory retain:

- `HUMAN_REVIEW_40_COMPLETED.csv`, `HUMAN_AI_JOINED_40.csv`, `HUMAN_REVIEW_SUMMARY.json` (pre-execution review analysis; its planned sensitivity status is historical).
- `initial_ai_label_confusion.csv`, `later_ai_label_confusion.csv`, `harmonized_later_ai_label_confusion.csv`.
- `FOUR_FLAGGED_PAIRS_SAMPLE_EVIDENCE.md`, `HUMAN_REVIEW_SENSITIVITY_PLAN.json`, `run_human_review_sensitivity_cuda.py`, `README.md` (the plan and initial README are historical preparation artifacts, not completed run reports).
- `SENSITIVITY_EVALUATION_20261208_201550_674170.json` — completed run configuration, checks and results, reported written locally.
- `SENSITIVITY_METRICS_20261208_201550_674170.csv` — completed aggregate/per-language metrics, reported written locally; inspect before quoting per-language results.
- `SENSITIVITY_EXCLUDED_SAMPLE_LOSSES_20261208_201550_674170.csv` — completed sample-level losses, reported written locally; inspect before quoting individual sample losses.

All three completed run artifacts should be included in the final internal archive and verified during handover. No public redistribution permission is asserted.

# 73. Completed Interactive Demo and Finalization Status

## 73.1 Additional actual local generation

Section 70 recorded eight fixed-case calls and an interactive prompt waiting for optional history. The subsequent terminal transcript now confirms completion of the custom request and clean exit using `q` at the language prompt.

| Field | Recorded value |
|---|---|
| Language | en |
| Context | [] |
| Input | i did study what about you |
| Actual response | i am a teacher , i'm a teacher. |
| Model | Seq2Seq_LSTM_v1.0 |
| Generation seconds | 0.13058649999948102 |
| Token count | 10 |
| Ended with EOS | true |

The two fixed-case runs and the custom request together comprise nine successful calls (five distinct input/context configurations), all nonempty and EOS-terminated. Mean generation latency across these nine calls is approximately 151.6052 ms on CPU, excluding model loading. The custom reply is loosely related but repetitious and not a strong direct answer. The no-repeat token-trigram constraint cannot prevent all semantic repetition. These are local demonstrations, not independent benchmark examples or evidence of broad generation quality. Custom-input execution is now verified for the one supplied English request; no custom Arabic test is claimed. No additional inference was executed while updating the documentation.

## 73.2 Current completion register

- Dataset engineering, frozen Seq2Seq implementation/training/optimization, standalone export, local adapter/isolation tests, notebook organization, reproducibility instructions, figures and architecture diagrams: complete within previously documented scope.
- Academic report contribution and seven-slide presentation: prepared; their earlier human-review-pending descriptions and initial sensitivity numbers require the Step 7 results to be incorporated before final team submission. This README update does not modify those two files.
- Live demo: fixed cases and one interactive custom request completed on the real local CPU model; team application integration remains pending.
- Targeted independent-human-review workstream: supplied 40-case labels received, agreement computed, four disputed cases inspected and extended sensitivity evaluation completed. Reviewer independence is not independently authenticated; the review is not exhaustive, and human disagreement remains visible.
- Original dataset/model and primary held-out evaluation: retained unchanged; no new training required by these targeted results.
- Final internal archive: pending insertion of new evidence and updated documentation, CRC, expected-file and frozen-hash verification, privacy/permission checks and actual receipt. The whole large ZIP has not been inspected in this update.
- Three-model common-benchmark comparison, instructor eligibility confirmation where needed, team application integration and final team presentation: pending.

**Preservation note:** Sections 71–73 and a new dated top status are additive. All bytes of the supplied previous 70-section master are preserved. Earlier pending statements remain as historical milestones; this latest section supersedes them. AI assistance in review analysis, documentation and coding must be disclosed and understood by Hana. No fabricated run files, new benchmark outputs, independent reviewer authentication or exhaustive leakage claim are supplied.


---

# 74. Step 8 — Final Local Handover Status and Team Quick Start

## 74.1 Completed local preparation (December 8, 2026)

This section supersedes earlier pending-status statements without rewriting historical experiments. The individual contribution is ready for final archive creation and internal transfer, subject to the checks below. It is not a claim that the full three-model project has been completed.

| Deliverable / check | Latest recorded status |
|---|---|
| Dataset and Seq2Seq model | Frozen Anees v1.0 and Seq2Seq_LSTM_v1.0 retained; no new training or dataset/weight changes. |
| Figures and diagrams | 68/68 reference files matched, including 18 charts, three diagrams, source tables and regeneration materials. Step 3 figures retain their historical scope. |
| Notebooks and export | 5/5 exact reference matches after restoring the verified notebook. Historical saved outputs retained; no end-to-end replay claimed. |
| Report and presentation/demo | 4/4 exact reference matches in the local check. Updated report and seven-slide deck include the targeted 40-case human review and extended sensitivity; the presentation/demo guide records nine demonstrated calls. |
| Targeted human review materials | 16/16 reference matches. Four disputed full-equivalence labels remain; reviewer independence is not independently authenticated. |
| Frozen assets | 5/5 matches: three dataset split files, frozen model weights and shared generation benchmark. |
| Extended sensitivity outputs | 3/3 present; implemented JSON/CSV consistency checks passed. Excluded 18 validation and 12 test samples from aggregation only; original metrics remain primary. |
| Local environment | `pip check`: No broken requirements found. Updated `requirements.txt` has 11/11 required local pins, CUDA 12.8 package index and no machine-specific torch wheel URL, as checked by the local script. |
| Master README | Step 7 reference matched 1/1 at the recorded check. This additive Step 8 revision changes the documentation hash intentionally; the accompanying checker reference is updated accordingly. |
| Pre-archive verification | `PRE-ZIP CHECK: PASS` for 605/605 required nonempty files before this documentation-only revision. A new run after installing the revised README and checker is recommended; it has not yet been executed. |
| Full local inventory | `HANA_FULL_PROJECT_INVENTORY.txt` recorded 612 files, 2.2184 GiB, before this documentation-only revision. The inventory excluded virtual environments, selected caches and `.git`. It is a path/size inventory, not a hash check of every file. |
| New final ZIP and recipient acceptance | Pending. The old ZIP and `old/` folder were reported deleted. Do not follow historical instructions for patching the old archive. |

The latest extended sensitivity changes are approximately -0.000753% (validation) and +0.000902% (test), relative to the reproduced original token losses. This is targeted post-hoc evidence for Hana's model only, not proof of zero leakage, not a new blind test, and not evidence that the other models are insensitive to the same cases.

## 74.2 Where each teammate should start

All paths in the table are relative to the **inner** project directory unless stated otherwise.

| Teammate / responsibility | Start here | Required action |
|---|---|---|
| Sadek — scratch Transformer and optional RAG | `data/processed/anees_v1/`, `experiments/shared_test_evaluation/test_generation_benchmark.jsonl`; Sections 25–28, 46, 71–72 | Use the frozen splits, finalize configurations on validation, generate predictions for the fixed benchmark. Keep held-out references and audit data out of RAG retrieval and training. |
| Toqa — pretrained Transformer | Same frozen split and benchmark paths; Sections 25–28 and 46 | Preserve sample IDs and split membership; use model-appropriate tokenization without changing the shared text records. |
| Zenab — generation and evaluation | `experiments/seq2seq/final_model_v1/test_evaluation/`; Sections 43–46, 64, 71–72 | Compare predictions joined by sample ID using consistent text metrics and hardware/latency reporting. Tune alternative decoding on validation only and keep the frozen Seq2Seq baseline separate. |
| Basmala — application integration | `models/Seq2Seq_LSTM_v1.0/adapter.py`, `reports/presentation/demo_seq2seq.py`; Sections 53–54, 64, 70, 73 | Load the final isolated adapter, retain all seven model-folder files, and test the real multi-model integration. |
| Whole team — report and presentation | `reports/Hana_Academic_Report_Contribution.docx`, `reports/presentation/Hana_Presentation_Contribution.pptx`, `reports/presentation/PRESENTATION_AND_DEMO_GUIDE.md`, `reports/final_visualizations/`; Sections 66, 68–73 | Assemble Hana's contribution with the other owners' actual results and acknowledge limitations and AI assistance. |

### Shared dataset and evaluation rules

Use `data/processed/anees_v1/train.jsonl` (548,748 samples) for training, `validation.jsonl` (67,710) for model selection, and `test.jsonl` (75,427) for held-out evaluation. The shared benchmark contains 1,000 examples (500 Arabic, 500 English). Generate one prediction per stable `sample_id` using `language`, chronological `context` and `input`; the reference `response` is for scoring only. Do not tune on the test benchmark, replace difficult prompts, silently discard failures or compare token-level perplexities across incompatible tokenizers/objectives. Report context handling, decoding settings, model size, hardware and timing scope. Use the original full-test metrics and present the post-hoc sensitivity separately. Existing predictions and metrics are stored in `experiments/seq2seq/final_model_v1/test_evaluation/`.

### Model interface and local execution

The common interface is `generate_response(text: str, language: str, context=None, **generation_options)` in `models/Seq2Seq_LSTM_v1.0/adapter.py` (Section 64). Supported languages are `en` and `ar`; `context` is a chronological list of strings (at most the last two turns are used). The return dictionary contains `response`, `model_name`, `generation_time_seconds`, `token_count` and `ended_with_eos`. Frozen decoding options cannot be overridden through this adapter. Invalid inputs are rejected. CPU is the tested local generation default; local Arabic CUDA autoregressive generation is not certified. Import the adapter once using its explicit file path, not a generic `inference` import. Timing excludes model loading.

Create a separate compatible environment rather than copying Hana's `venv`. The recorded Windows environment uses Python 3.11.3, PyTorch 2.11.0+cu128 and tokenizers 0.23.3. The inner-root `requirements.txt` records local pins, not a portable lockfile or an exact historical Colab environment. A fresh installation on another machine has not been verified; use compatible platform-specific dependencies if necessary. For the demonstration, run from the inner project directory:

```powershell
python -B reports/presentation/demo_seq2seq.py
python -B reports/presentation/demo_seq2seq.py --interactive
```

The historical notebooks are experimental records and are not required for inference. Do not run their export, training or dataset-writing cells simply to use the frozen model. See `notebooks/NOTEBOOKS_README.md` for their reading and recovery guide.

## 74.3 Final archive and sharing checklist

Preserve the outer-root audit folders together with the inner project. The updated `FINAL_HANDOVER_INSTRUCTIONS.txt` replaces the earlier small-update/old-ZIP instructions. Run `python -B ..\CHECK_HANA_BEFORE_ZIP.py` from the inner project after installing this README and its matching checker. The checker is read-only; its new reference hash is intentional. Create one new ZIP outside the project tree, excluding `venv`, `.venv`, `old`, `.git`, `__pycache__` and temporary caches. Preserve training checkpoints, raw/processed data, intermediate evidence and reports. After creation check archive CRC, unique paths, expected members and excluded paths. Confirm recipient extraction and model execution; archive CRC alone is not a full scientific or integration validation.

Internal academic use, training and team sharing permission was reported by Hana; public redistribution is not confirmed. Keep private review mappings and any held-out dialogue evidence internal and away from blind reviewers and model-selection workflows. Review the archive for personal or sensitive material before sharing. Do not index the held-out benchmark, references, audit mappings or test examples in the optional RAG system. Instructor confirmation of dataset eligibility remains separate from dataset-owner permission.

**Remaining work:** create and verify the final archive, confirm team receipt, perform the common three-model evaluation and actual application integration, assemble the complete team report/deck, and resolve instructor eligibility where needed. No additional retraining or dataset/model edits are required by the recorded targeted sensitivity evidence. Hana remains responsible for reviewing, understanding and disclosing AI-assisted work.

**Revision integrity:** this Section 74 and the dated front-matter update are additive. All original bytes of the supplied 73-section README remain in their original order. The verification script changes only its expected master README SHA-256; no checks are removed or relaxed. The recorded pre-ZIP PASS refers to the previous version, not to a new run on the revised files.

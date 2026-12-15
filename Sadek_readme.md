# Multilingual Neural Dialogue Generation — Transformer From Scratch

**Workstream Owner:** Sadek  
**Track:** Custom Transformer Architecture (`DialogueTransformer`) & RAG Bonus  
**Dataset:** `Anees` Multilingual Dialogue Dataset (`v1.0` — Arabic & English)  

---

## 1. Completed Milestones & Summary

To date, the core **Transformer From Scratch** pipeline has been designed, implemented, validated via pilot runs, scaled to the full dataset, and verified through qualitative inference tests.

### Completed Work
* **Environment & Data Pipeline Setup:**
  * Configured cross-platform execution pipelines supporting both local CUDA hardware (`NVIDIA RTX 4050`) and cloud GPU environments (`Google Colab Tesla T4`) via `gdown` and Google Drive synchronization.
  * Integrated the shared 24,000-token SentencePiece BPE model (`anees_sp_bpe_24k.model`) with custom control tokens (`<pad>`, `<unk>`, `<bos>`, `<eos>`, `<sep>`, `<ar>`, `<en>`).
  * Built `AneesDialogueDataset` and dynamic padding `collate_fn` to handle multi-turn dialogue context (`max_src_len=128`, `max_tgt_len=64`).
* **Custom Transformer Architecture (`DialogueTransformer`):**
  * Implemented a sequence-to-sequence Encoder-Decoder Transformer from scratch in PyTorch (~**25.78M parameters**).
  * Built custom sinusoidal `PositionalEncoding`, multi-head attention, feed-forward sublayers, residual connections, layer normalization, padding masks, and causal look-ahead masks without high-level `nn.Transformer` wrappers.
* **Pilot Training & Sanity Verification:**
  * Trained an initial pilot model on **20,000 samples** for **5 epochs** (`lr=5e-4`, `batch_size=64`) to validate gradient flow, loss convergence, and checkpoint serialization (`pilot_best.pt`, `Val Loss: 6.2248`, `Val PPL: 505.12`).
* **Full-Scale Training & Checkpoint Backup:**
  * Scaled training to the entire **548,748 training samples** (4,000 validation samples) for **10 epochs** (`lr=3e-4`, `batch_size=64`, AdamW optimizer, `OneCycleLR` scheduler, FP16 mixed precision via `autocast` + `GradScaler`, and `label_smoothing=0.1`).
  * Achieved steady convergence down to **Validation Loss: 5.1959** (`Val PPL: 181.05`) at Epoch 10.
  * Saved and backed up the best model weights (`full_best.pt`) securely to Google Drive (`/content/drive/MyDrive/NLP_Final_Project_Checkpoints/full_best.pt`).
* **Qualitative Inference Verification:**
  * Implemented `greedy_generate` and verified significant improvements between `pilot_best.pt` and `full_best.pt` across single-turn Arabic, multi-turn context-aware Arabic, and English prompts (eliminating repetition loops and enforcing accurate language switching).

---

## 2. Model Configuration & Hyperparameters

```json
{
  "vocab_size": 24000,
  "pad_id": 0,
  "d_model": 384,
  "num_heads": 6,
  "num_layers": 4,
  "d_ff": 1536,
  "dropout": 0.1,
  "max_src_len": 128,
  "max_tgt_len": 64,
  "total_parameters": 25781760
}
```

### Training Settings (Full Run)
* **Dataset Split Used:** 548,748 train samples | 4,000 validation samples
* **Batch Size:** 64 (8,575 batches/epoch)
* **Epochs:** 10 (~16.6 minutes/epoch on Tesla T4)
* **Optimizer:** AdamW (`lr=3e-4`, `betas=(0.9, 0.98)`, `eps=1e-9`, `weight_decay=0.01`)
* **Scheduler:** `OneCycleLR` (`max_lr=3e-4`, `pct_start=0.1`)
* **Loss Function:** `CrossEntropyLoss` (`ignore_index=0`, `label_smoothing=0.1`)
* **Precision & Regularization:** AMP `fp16` mixed precision + gradient clipping (`max_norm=1.0`)

---

## 3. Training Logs & Convergence Progression

### Pilot Run (20,000 Samples — 5 Epochs)
| Epoch | Train Loss | Val Loss | Val Perplexity (PPL) |
| :--- | :---: | :---: | :---: |
| 01 | 7.7042 | 6.9061 | 998.35 |
| 02 | 6.6416 | 6.4980 | 663.84 |
| 03 | 6.2711 | 6.3056 | 547.64 |
| 04 | 6.0373 | 6.2346 | 510.08 |
| **05 (Best)** | **5.9207** | **6.2248** | **505.12** |

### Full Training Run (548,748 Samples — 10 Epochs)
| Epoch | Train Loss | Val Loss | Val Perplexity (PPL) | Time (s) |
| :--- | :---: | :---: | :---: | :---: |
| 01 | 6.2063 | 5.9812 | 395.90 | 998.1 |
| 02 | 5.2341 | 5.6389 | 281.15 | 995.4 |
| 03 | 5.0450 | 5.4859 | 241.27 | 996.1 |
| 04 | 4.9408 | 5.3944 | 220.17 | 999.6 |
| 05 | 4.8689 | 5.3231 | 205.01 | 999.5 |
| 06 | 4.8089 | 5.2820 | 196.76 | 997.4 |
| 07 | 4.7559 | 5.2367 | 188.05 | 996.9 |
| 08 | 4.7085 | 5.2093 | 182.97 | 1000.1 |
| 09 | 4.6698 | 5.1988 | 181.05 | 998.6 |
| **10 (Best)** | **—** | **5.1959** | **~180.53** | **—** |

---

## 4. Qualitative Inference Comparison (`Pilot` vs. `Full Model`)

Using `greedy_generate(..., max_new_tokens=40)`:

1. **Arabic Greeting (`ar`)**
   * **Input:** `السلام عليكم، كيف حالك اليوم؟`
   * **Pilot Output:** `نعم، أنا لا أعرف ما يرام، هل يمكنك أن يكون لديك أي شيء؟` *(incoherent)*
   * **Full Model Output:** `أنا بخير، فقط أشاهد بعض الأفلام، وأنت؟` *(fluent, natural, contextually appropriate)*

2. **Multi-Turn Arabic Dialogue with Context (`ar`)**
   * **Context:** `['مساء الخير، عامل إيه؟']`
   * **Input:** `عندك اقتراح لفيلم كويس نتفرج عليه الليلة؟`
   * **Pilot Output:** `نعم، لقد كنت في الواقع، لقد كنت في الواقع...` *(infinite repetition loop)*
   * **Full Model Output:** `أنا فقط حصلت على بعض العمل في المنزل.` *(coherent, terminates properly at `<eos>`)*

3. **English Prompt (`en`)**
   * **Input:** `Hello, how can you help me today?`
   * **Pilot Output:** `هذا رائع، هل كان لديك أي شيء؟` *(wrong language)*
   * **Full Model Output:** `Hello, I'm here to check out this book.` *(correct `<en>` language adherence and grammar)*

---

## 5. Saved Artifacts & Locations

* **Best Full-Training Checkpoint:** `/content/drive/MyDrive/NLP_Final_Project_Checkpoints/full_best.pt`
  * Contains keys: `config`, `model_state_dict`, `val_loss` (`5.1959`), and `epoch` (`10`).
* **Best Pilot Checkpoint (Local):** `D:\Semester Seven\NLP\Final Project\transformer_project\transformer_scratch_checkpoints\pilot_best.pt`
* **Tokenizer Model:** `anees_sp_bpe_24k.model` (24k BPE vocabulary)

---

## 6. Remaining Tasks (Next Session Roadmap)

To complete all deliverables assigned to **Sadek** in the project execution plan:

1. **Standardized Inference Contract (`generate_response`):**
   * Wrap `full_best.pt` into a standalone, documented inference module supporting both **greedy decoding** (for evaluation) and **sampling (`temperature`, `top_k`, `top_p`)** (for interactive chat).
   * Match the team's agreed return schema (`response`, `model_name`, `generation_time_seconds`) for integration with **Basmala** (UI) and **Zenab** (cross-model evaluation).
2. **Held-Out Test & Benchmark Evaluation:**
   * Run a single final evaluation pass on the untouched `test.jsonl` split to record **Test Loss** and **Test Perplexity** (overall, Arabic, and English).
   * Generate responses on `test_generation_benchmark.jsonl` and export training/validation loss curves and error analysis examples.
3. **RAG Bonus Workstream:**
   * Build the document ingestion and chunking pipeline over the agreed project documentation.
   * Generate embeddings, configure a local vector store (e.g., FAISS/Chroma), and connect retrieval to response generation.
   * Document test questions, retrieved passages, and system limitations.
4. **Final Report & Presentation:**
   * Consolidate Transformer architecture details, scaling experiments, evaluation tables, and RAG documentation into the final team report and slides.
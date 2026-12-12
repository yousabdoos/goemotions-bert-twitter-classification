# Tweet Emotion Classifier: Fine-Tuned BERT vs. 1-Layer LSTM

A comparative Natural Language Processing (NLP) project evaluating a **1-Layer LSTM** trained from scratch against a **fine-tuned `bert-base-cased`** Transformer on multi-class emotion classification using the `dair-ai/emotion` Twitter dataset, complete with error analysis, class-weighted multi-seed stability testing, and an interactive **Gradio** demo.

---

## Project Overview

Short-form social media text often expresses subtle emotional nuances, slang, and rare emotion categories. This project benchmarks two distinct sequence modeling paradigms on the same 6-class emotion task:

1. **Baseline Model (1-Layer LSTM):** Word-level tokenization with a vocabulary built strictly from the training split (`count >= 2`, `7,401` tokens, `MAX_LEN = 64`), trained from scratch using packed padded sequences.
2. **Transformer Model (`bert-base-cased`):** Pre-trained contextual representations with WordPiece subword tokenization, linear warmup scheduling, gradient clipping, and validation Macro-F1 checkpointing.
3. **Imbalance & Stability Study (Bonus):** Evaluates inverse-frequency class-weighted `CrossEntropyLoss` across three random seeds (`20`, `200`, `2000`) to measure variance and minority-class impact.
4. **Interactive Demo:** Side-by-side **Gradio** web interface comparing real-time probability distributions from both saved models.

---

## Dataset: `dair-ai/emotion`

* **Source:** English Twitter messages annotated across **6 basic emotions** (*Saravia et al., EMNLP 2018*).
* **Size:** **20,000** lowercased, punctuation-stripped tweets (mean length: `19.2` words / `22.8` BERT WordPiece tokens; 99th percentile: `59` BERT tokens; `0` missing values).

| Split | Samples | Share |
| :--- | :---: | :---: |
| **Train** | 16,000 | 80% |
| **Validation** | 2,000 | 10% |
| **Test** | 2,000 | 10% |

### Class Distribution (Training Split)

| ID | Emotion | Train Count | Share (%) |
| :---: | :--- | :---: | :---: |
| `0` | **Sadness** | 4,666 | 29.16% |
| `1` | **Joy** | 5,362 | 33.51% |
| `2` | **Love** | 1,304 | 8.15% |
| `3` | **Anger** | 2,159 | 13.49% |
| `4` | **Fear** | 1,937 | 12.11% |
| `5` | **Surprise** | 572 | 3.58% |

---

## Model Architectures & Training Setup

| Component | 1-Layer LSTM Baseline | Fine-Tuned BERT |
| :--- | :--- | :--- |
| **Backbone** | `nn.Embedding(128)` $\rightarrow$ `nn.LSTM(128)` $\rightarrow$ `Dropout(0.3)` $\rightarrow$ `Linear(6)` | `bert-base-cased` (`110M` params) + sequence classification head |
| **Tokenization** | Whitespace split (`vocab_size = 7,401`, train-only) | `BertTokenizerFast` WordPiece (`max_length = 64`) |
| **Optimizer & LR** | `Adam` (`lr = 1e-3`) | `AdamW` (`lr = 5e-5`, `weight_decay = 0.01`, 10% linear warmup) |
| **Batch Size / Epochs** | `64` / `10` epochs | `16` / `4` epochs (gradient norm clipped at `1.0`) |
| **Model Selection** | Best Validation Macro-F1 (`0.8884`) | Best Validation Macro-F1 (`0.9186`) |

---

## Experimental Results (Test Set — 2,000 Samples)

Fine-tuned BERT outperforms the scratch-trained LSTM across **every emotion category**, achieving a **+2.95%** gain in Accuracy and a **+4.21%** gain in Macro-F1, with the largest improvement (**+9.75% F1**) on the rarest class (`surprise`).

| Metric / Emotion | 1-Layer LSTM | Fine-Tuned BERT | Improvement |
| :--- | :---: | :---: | :---: |
| **Sadness (F1)** | 0.9457 | **0.9675** | `+0.0218` |
| **Joy (F1)** | 0.9306 | **0.9484** | `+0.0178` |
| **Love (F1)** | 0.8050 | **0.8221** | `+0.0171` |
| **Anger (F1)** | 0.8993 | **0.9377** | `+0.0384` |
| **Fear (F1)** | 0.8442 | **0.9043** | `+0.0601` |
| **Surprise (F1)** | 0.6667 | **0.7642** | `+0.0975` |
| **Overall Accuracy** | **90.20%** | **93.15%** | **`+2.95%`** |
| **Macro-F1** | **0.8486** | **0.8907** | **`+4.21%`** |

### Bonus: Class-Weighted Loss & Multi-Seed Stability (`bert-base-cased`)

Training with balanced class weights across three seeds confirms low variance and strong minority-class recall:

| Seed | Test Accuracy | Test Macro-F1 | Surprise F1 |
| :---: | :---: | :---: | :---: |
| `20` | 0.9285 | 0.8901 | 0.7801 |
| `200` | 0.9335 | 0.8952 | 0.7639 |
| `2000` | 0.9265 | 0.8748 | 0.6731 |
| **Mean ± Std** | **0.9295 ± 0.0029** | **0.8867 ± 0.0087** | **0.7390 ± 0.0471** |

---

## Key Error Analysis Insights

1. **Negation & Nuance:** Short negated statements (e.g., *"i don t feel particularly agitated"*) occasionally trigger high-confidence false positives due to strong lexical cues (`agitated` $\rightarrow$ `anger`).
2. **Overlapping Emotion Boundaries:** Adjacent emotions—such as `joy` vs. `love` in romantic tweets, or `fear` vs. `anger` in high-stress contexts—account for the majority of off-diagonal confusion matrix entries.
3. **Out-of-Vocabulary & Punctuation Sensitivity:** Whitespace splitting in the LSTM maps punctuated tokens (e.g., `party!`, `can't`) to `<UNK>`, whereas BERT's WordPiece tokenizer preserves subword semantics.

---

## Repository Structure

```text
├── emotion_bert_vs_lstm.ipynb   # Complete notebook (EDA, LSTM, BERT, Bonus, Gradio GUI)
└── README.md                    # Project documentation and benchmark results
```

> **Note:** Trained model artifacts (`saved_bert/` ~430 MB and `lstm_bundle.pt`) are excluded from Git tracking due to file size limits and are stored in the saved Kaggle notebook output.

---

## How to Run

### Option 1: Full Training & Evaluation (Kaggle / Google Colab with GPU)
1. Upload `emotion_bert_vs_lstm.ipynb` to **Kaggle** (enable **GPU T4 x2** and **Internet**).
2. Run all cells sequentially from **Imports** through **Gradio GUI** to reproduce dataset plots, train both models, export weights, and launch the live shareable Gradio link.

### Option 2: Instant Inference with Saved Weights on Kaggle
1. Open the notebook in a fresh Kaggle session and click **Add Input $\rightarrow$ Your Work** to attach the saved notebook version containing `saved_bert` and `lstm_bundle.pt`.
2. Update the two model paths in the **Gradio GUI** cell to point to `/kaggle/input/<notebook-slug>/saved_bert` and `/kaggle/input/<notebook-slug>/lstm_bundle.pt`.
3. Run only **Cell 1 (Imports)** and the **Gradio GUI** cell to launch the interface immediately without retraining.
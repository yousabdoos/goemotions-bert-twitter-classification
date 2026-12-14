# Tweet Emotion Classification: Fine-Tuned BERT vs. LSTM Baseline

Re-implementation and comparative evaluation of a Transformer-based emotion classifier (`bert-base-cased`) against a 1-layer LSTM baseline on the six-class **`dair-ai/emotion`** dataset, complete with multi-seed statistical stability analysis and an interactive Gradio demo.

---

## 1. Reference Paper
* **Title:** *[Insert Chosen Paper Title]*
* **Authors & Year:** *[Insert Authors, Year (2019 or later)]*
* **Link:** *[Insert arXiv / IEEE / ACL Anthology URL]*
* **Task:** Multi-class Emotion Classification in Text

---

## 2. Dataset
* **Name:** `dair-ai/emotion` (English Twitter Emotion Dataset)
* **Source Link:** [https://huggingface.co/datasets/dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion)
* **Classes (6):** `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`
* **Splits (20,000 total):**
  * **Train:** 16,000 samples (80%)
  * **Validation:** 2,000 samples (10%)
  * **Test:** 2,000 samples (10%)

---

## 3. Repository Structure
```text
├── emotion_bert_vs_lstm.ipynb   # Main notebook: EDA, preprocessing, LSTM & BERT training, multi-seed bonus, evaluation
├── app.py                       # Standalone Gradio inference script (optional mirror of the notebook demo cell)
├── requirements.txt             # Python dependencies
├── README.md                    # Project setup and execution instructions
└── outputs/                     # Saved evaluation plots (class_distribution.png, length_distribution.png, confusion_matrix.png)
```

---

## 4. Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 5. How to Run

### Option A: Run Training & Evaluation (Kaggle / Google Colab)
1. Open `emotion_bert_vs_lstm.ipynb` in Kaggle or Google Colab with a **GPU accelerator (T4 / P100)** enabled.
2. Run all cells sequentially to:
   * Download `dair-ai/emotion` and generate EDA plots.
   * Train and evaluate the 1-layer **LSTM baseline** (saves `lstm_bundle.pt`).
   * Fine-tune **`bert-base-cased`** (saves weights and tokenizer to `saved_bert/`).
   * Execute the **3-seed stability evaluation** and generate `confusion_matrix.png` and training curves.

### Option B: Launch the Interactive Gradio Demo
1. Ensure `saved_bert/` (containing `config.json`, `model.safetensors`, and tokenizer files) and `lstm_bundle.pt` are present in the working directory or mounted under `/kaggle/input/`.
2. Run the final Gradio cell in `emotion_bert_vs_lstm.ipynb` to start the web interface and open the generated `.gradio.live` link.

---

## 6. Team Contributions
| Member Name | Student ID | Contribution |
| :--- | :--- | :--- |
| *[Member 1]* | *[ID]* | *[e.g., Literature review, data loading & EDA]* |
| *[Member 2]* | *[ID]* | *[e.g., LSTM baseline architecture & training]* |
| *[Member 3]* | *[ID]* | *[e.g., BERT fine-tuning & hyperparameter tuning]* |
| *[Member 4]* | *[ID]* | *[e.g., Multi-seed bonus experiments & statistical analysis]* |
| *[Member 5]* | *[ID]* | *[e.g., Error analysis, confusion matrix & plots]* |
| *[Member 6]* | *[ID]* | *[e.g., Gradio web app deployment & repository documentation]* |
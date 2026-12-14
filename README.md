# Tweet Emotion Classification: Fine-Tuned BERT vs. LSTM Baseline

Re-implementation and comparative evaluation of a fine-tuned Transformer encoder (`bert-base-cased`) against a 1-layer LSTM baseline on the six-class **`dair-ai/emotion`** dataset, complete with a multi-seed statistical stability study and an interactive Gradio demo.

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
* **Total Samples:** 20,000 English tweets across **6 emotion classes**: `sadness`, `joy`, `love`, `anger`, `fear`, and `surprise`.
* **Dataset Splits:**
  * **Training Set:** 16,000 samples (80%)
  * **Validation Set:** 2,000 samples (10%)
  * **Test Set:** 2,000 samples (10%)

---

## 3. Repository Structure
```text
├── emotion_bert_vs_lstm.ipynb   # Complete pipeline: EDA, preprocessing, LSTM & BERT training, multi-seed bonus, Gradio UI
├── requirements.txt             # Python package dependencies
├── README.md                    # Project setup, execution guide, and results summary
├── saved_bert/                  # Fine-tuned bert-base-cased weights (config.json, model.safetensors, tokenizer files)
├── lstm_bundle.pt               # Serialized 1-layer LSTM checkpoint, vocabulary, label mapping, and max_len
└── outputs/                     # Saved figures (class_distribution.png, length_distribution.png, confusion_matrix.png)
```

---

## 4. Installation & Setup

### Option A: Run on Kaggle (Recommended)
1. Upload `emotion_bert_vs_lstm.ipynb` to Kaggle and enable a **GPU accelerator** (`GPU T4 x2` or `GPU P100`).
2. Attach the two saved Kaggle Models under **Input $\rightarrow$ Models**:
   * **`emotion-models-BERT`** (contains `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`)
   * **`emotion-models-LSTM`** (contains the unpacked `lstm_bundle/` checkpoint directory)
3. Run the notebook cells. The Gradio cell automatically detects the mounted `/kaggle/input` artifacts, re-packs the LSTM checkpoint into `lstm_bundle.pt` at runtime, and launches a public `.gradio.live` link.

### Option B: Run Locally
1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   pip install -r requirements.txt
   ```
2. **Verify model artifacts:** Ensure `saved_bert/` and `lstm_bundle.pt` are placed in the root project directory (or run the training cells in `emotion_bert_vs_lstm.ipynb` from scratch to generate them).
3. **Launch the notebook:**
   ```bash
   jupyter notebook emotion_bert_vs_lstm.ipynb
   ```

---

## 5. Methodology & Model Architectures

1. **Preprocessing:**
   * **LSTM Pipeline:** Lowercased whitespace tokenization; vocabulary built strictly from the training split with `<PAD>` (`0`) and `<UNK>` (`1`) tokens; sequences padded/truncated to `max_len`.
   * **BERT Pipeline:** Subword WordPiece tokenization via `AutoTokenizer.from_pretrained("bert-base-cased")`, preserving uppercase orthographic cues (e.g., emphatic capitalization in `anger` and `surprise`).
2. **Baseline Model (1-Layer LSTM):**
   * Embedding layer (`padding_idx=0`) $\rightarrow$ 1-layer `nn.LSTM` $\rightarrow$ Linear classification head (6 classes).
3. **Transformer Model (`bert-base-cased`):**
   * Pretrained 12-layer BERT encoder (`AutoModelForSequenceClassification`, `num_labels=6`) fine-tuned with AdamW and Cross-Entropy Loss.

---

## 6. Experimental Results

*(Replace the bracketed values below with the final metrics printed by your notebook.)*

| Model | Test Accuracy | Macro F1-Score | Weighted F1-Score | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Reference Paper Model** | `[Paper Acc]` | `[Paper F1]` | — | Reported on the original paper dataset |
| **1-Layer LSTM (Baseline)** | `[XX.XX%]` | `[0.XXXX]` | `[0.XXXX]` | Trained from scratch on word tokens |
| **`bert-base-cased` (Ours)** | `[XX.XX%]` | `[0.XXXX]` | `[0.XXXX]` | Fine-tuned on `dair-ai/emotion` |

### Bonus Study: Multi-Seed Statistical Stability (3 Seeds)
To verify reproducibility across random weight initializations and data shuffling, both models were trained and evaluated across **3 independent random seeds** (`[e.g., 42, 123, 2024]`):

| Model | Mean Accuracy $\pm$ Std | Mean Macro F1 $\pm$ Std |
| :--- | :---: | :---: |
| **1-Layer LSTM (Baseline)** | `[XX.XX% ± X.XX%]` | `[0.XXXX ± 0.XXXX]` |
| **`bert-base-cased` (Ours)** | `[XX.XX% ± X.XX%]` | `[0.XXXX ± 0.XXXX]` |

---

## 7. Interactive Gradio Demo
The final cell of `emotion_bert_vs_lstm.ipynb` launches a side-by-side **`gr.Blocks`** web interface that compares normalized softmax probability distributions across all six emotions for **BERT (Fine-Tuned)** and **LSTM (Baseline)** on custom text or built-in example sentences.

---

## 8. Team Contributions
*Faculty of Computers & Artificial Intelligence — Capital University (Deep Learning Course)*

| Member Name | Student ID | Contribution |
| :--- | :--- | :--- |
| *[Member 1]* | *[ID]* | *[e.g., Paper selection, literature review, and report methodology]* |
| *[Member 2]* | *[ID]* | *[e.g., Dataset loading, EDA visualizations, and text preprocessing]* |
| *[Member 3]* | *[ID]* | *[e.g., 1-layer LSTM baseline implementation and training]* |
| *[Member 4]* | *[ID]* | *[e.g., `bert-base-cased` fine-tuning and validation hyperparameter tuning]* |
| *[Member 5]* | *[ID]* | *[e.g., Multi-seed bonus experiments and per-class error analysis]* |
| *[Member 6]* | *[ID]* | *[e.g., Kaggle model deployment, Gradio demo app, and GitHub documentation]* |
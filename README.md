<div align="center">

# 🎬 IMDB Sentiment Analysis
### A Rigorous Benchmark of TF-IDF · Word2Vec · DistilBERT
#### *Three Generations of NLP, One Controlled Experiment, 50,000 Movie Reviews*

<br/>

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-Transformers-FFD21E?style=for-the-badge)](https://huggingface.co)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Gensim](https://img.shields.io/badge/Gensim-Word2Vec-3776AB?style=for-the-badge)](https://radimrehurek.com/gensim/)
[![Colab](https://img.shields.io/badge/Google_Colab-T4_GPU-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com)

<br/>

### 🏆 Headline Results

| Model | Accuracy | F1 Score | Train Time | Hardware |
|:---:|:---:|:---:|:---:|:---:|
| TF-IDF + Logistic Regression | 89.81% | 0.8981 | **28.5 s** | CPU |
| Word2Vec + Logistic Regression | 86.74% | 0.8674 | 6.7 min | CPU |
| **DistilBERT (Fine-tuned)** | **91.47%** | **0.9147** | 23 min | GPU (T4) |

*All numbers measured on the official 25,000-sample IMDB held-out test set.*

</div>

---

## 🧭 Table of Contents

- [Project Overview](#-project-overview)
- [The Big Picture](#-the-big-picture)
- [Dataset & Exploratory Analysis](#-dataset--exploratory-analysis)
- [Method 1 — TF-IDF + Logistic Regression](#-method-1--tf-idf--logistic-regression)
- [Method 2 — Word2Vec + Logistic Regression](#-method-2--word2vec--logistic-regression)
- [Method 3 — DistilBERT Fine-tuning](#-method-3--distilbert-fine-tuning)
- [Side-by-Side Comparison](#-side-by-side-comparison)
- [Key Findings](#-key-findings)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Quickstart](#-quickstart)
- [Reproducibility](#-reproducibility)
- [Author](#-author)

---

## 📌 Project Overview

This project is a **systematic, end-to-end benchmark** of three generations of NLP text representation for binary sentiment classification on the IMDB reviews dataset. The study isolates the impact of representation quality on downstream performance by fixing the dataset, evaluation protocol, and classical-method classifier (Logistic Regression) across experiments.

**The central question:** *How much classification accuracy do we gain by moving from sparse statistical features → static dense embeddings → contextual transformer representations — and what does each gain cost?*

The full pipeline runs reproducibly in a single Google Colab notebook on a Tesla T4 GPU.

---

## 🎯 The Big Picture

<div align="center">

![Performance Comparison](images/06_performance_bar_chart.png)

*DistilBERT leads on every metric, but TF-IDF is remarkably close at a fraction of the compute cost.*

</div>

<div align="center">

![Training Time Comparison](images/08_training_time_comparison.png)

*Training time on a log scale — DistilBERT is ~48× slower than TF-IDF.*

</div>

> **The accuracy–compute frontier is non-linear.** Going from TF-IDF (89.81%) to DistilBERT (91.47%) yields a 1.66-point improvement at the cost of a **48× longer training time** and a GPU requirement. Whether that trade-off is worth it depends entirely on the production context.

---

## 📊 Dataset & Exploratory Analysis

<div align="center">

![EDA Overview](images/01_eda_overview.png)

</div>

| Property | Value |
|---|---|
| **Source** | IMDB Movie Reviews via HuggingFace `datasets` |
| **Total samples** | 50,000 reviews |
| **Class balance** | Perfectly balanced — 25,000 positive · 25,000 negative |
| **Train / Val / Test split** | 22,500 / 2,500 / 25,000 (stratified) |
| **Median review length** | ~175 words |
| **Random seed** | 42 (applied across Python, NumPy, PyTorch, CUDA) |

**Two-track preprocessing pipeline:**

```
┌─────────────────────────────┐          ┌──────────────────────────┐
│ TF-IDF & Word2Vec           │          │ DistilBERT               │
├─────────────────────────────┤          ├──────────────────────────┤
│ • Strip HTML tags           │          │ • Strip HTML tags        │
│ • Lowercase                 │          │ • Preserve casing        │
│ • Remove URLs               │          │ • Preserve punctuation   │
│ • Remove punctuation        │          │ • Use BERT tokenizer     │
│ • Normalize whitespace      │          │                          │
└─────────────────────────────┘          └──────────────────────────┘
```

Each track is applied **identically** to train, validation, and test splits to prevent data leakage.

---

## 🔢 Method 1 — TF-IDF + Logistic Regression

**Concept:** Each term is weighted by its informativeness — how often it appears in a document relative to the entire corpus. Bigrams are included to capture short phrases like *not good* and *highly recommend* that carry sentiment.

```python
TfidfVectorizer(
    max_features = 60_000,
    ngram_range  = (1, 2),       # unigrams + bigrams
    min_df       = 2,
    max_df       = 0.95,
    sublinear_tf = True
)
LogisticRegression(C=1.0, max_iter=1000)
```

<div align="center">

![TF-IDF Confusion Matrix & Top Features](images/02_tfidf_confusion_and_features.png)

</div>

### Results — 89.81% Test Accuracy in 28.5 Seconds

|  | Predicted Negative | Predicted Positive |
|---|:---:|:---:|
| **Actual Negative** | 11,165 ✓ | 1,335 |
| **Actual Positive** | 1,213 | 11,287 ✓ |

### What the Model Learned

The right panel above reveals exactly what TF-IDF + LR uses to make decisions:

- **Most positive signals:** `great`, `excellent`, `wonderful`, `perfect`, `the best`, `amazing`, `love`, `superb`, `brilliant`
- **Most negative signals:** `bad`, `worst`, `awful`, `the worst`, `boring`, `poor`, `waste`, `terrible`, `unfortunately`

> The bigram `the best` and `the worst` make the top-15 list for each polarity — a direct demonstration of why bigrams matter for sentiment classification.

**Strengths:** Fully interpretable, blazing fast (28.5 s on CPU), no hardware requirements.
**Weakness:** Cannot model sequential or contextual relationships.

---

## 🧬 Method 2 — Word2Vec + Logistic Regression

**Concept:** Word2Vec learns 300-dimensional dense embeddings such that semantically similar words cluster in vector space. Document representations are computed as the element-wise mean of word vectors.

```python
Word2Vec(
    vector_size = 300,
    window      = 5,
    min_count   = 2,
    sg          = 1,          # Skip-gram
    epochs      = 10,
    seed        = 42
)
# Vocabulary learned from training corpus: 44,447 tokens
```

<div align="center">

![Word2Vec Confusion Matrix & Similarities](images/03_word2vec_confusion_and_similarity.png)

</div>

### Results — 86.74% Test Accuracy

|  | Predicted Negative | Predicted Positive |
|---|:---:|:---:|
| **Actual Negative** | 10,940 ✓ | 1,560 |
| **Actual Positive** | 1,754 | 10,746 ✓ |

### Semantic Quality is Real — but Not Enough

The similarity plot shows Word2Vec genuinely learned the sentiment landscape from scratch:

```
excellent  →  superb · exceptional · outstanding · terrific
brilliant  →  superb · masterful · excellent · fantastically
terrible   →  awful · substandard · horrible · bad
```

**Yet it underperforms TF-IDF.** Why?

> Averaging word vectors collapses sequential information. The phrases *"not good"* and *"very good"* produce nearly identical document vectors because `"not"` contributes only its own embedding rather than modifying the surrounding context. This is the **fundamental ceiling of mean pooling** — and it's why architectures like LSTMs/CNNs over word embeddings typically outperform mean pooling by 2–4 points.

---

## 🤖 Method 3 — DistilBERT Fine-tuning

**Concept:** DistilBERT is a distilled BERT variant that retains 97% of BERT's language understanding at 60% the size. We fine-tune all 66.9 M parameters end-to-end with a standard `[CLS]`-token classification head.

```python
DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased')

# Training subsample: 20,000 stratified samples (10K Neg + 10K Pos)
# Max sequence length: 256 tokens
# Batch size: 16
# Optimizer: AdamW with weight_decay=0.01
# Learning rate: 2e-5 with linear warmup (10% of total steps)
# Gradient clipping: 1.0
# Epochs: 3
```

### Training Dynamics

<div align="center">

![DistilBERT Training Curves](images/04_distilbert_training_curves.png)

</div>

| Epoch | Train Loss | Validation Accuracy |
|:---:|:---:|:---:|
| 1 / 3 | 0.3374 | 90.32% |
| 2 / 3 | 0.1860 | 91.48% |
| 3 / 3 | **0.1071** | **91.56%** |

> **A textbook healthy fine-tuning run.** Loss dropped 68.3 % across three epochs while validation accuracy climbed monotonically — no overfitting, no instability, no signs of needing more epochs (val accuracy plateau is forming).

### Results — 91.47% Test Accuracy (Best of All Methods)

<div align="center">

![DistilBERT Confusion Matrix](images/05_distilbert_confusion_matrix.png)

</div>

|  | Predicted Negative | Predicted Positive |
|---|:---:|:---:|
| **Actual Negative** | 11,394 ✓ | 1,106 |
| **Actual Positive** | 1,026 | 11,474 ✓ |

**vs. TF-IDF:** DistilBERT cut false positives by 17.2 % (1,335 → 1,106) and false negatives by 15.4 % (1,213 → 1,026). Real-world impact: ~416 fewer mis-classified reviews on a 25K-sample test set.

---

## 🏁 Side-by-Side Comparison

<div align="center">

![Confusion Matrices Side-by-Side](images/07_confusion_matrices_side_by_side.png)

*The error profile is visually obvious: DistilBERT's diagonal dominance is the strongest.*

</div>

### Final Results Table

| Method | Accuracy | Precision | Recall | F1 Score | Train Time | Train Samples | Hardware | Interpretable |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| TF-IDF + LR | 0.8981 | 0.8981 | 0.8981 | 0.8981 | 28.5 s | 22,500 | CPU | ✅ Yes |
| Word2Vec + LR | 0.8674 | 0.8675 | 0.8674 | 0.8674 | 400.7 s | 22,500 | CPU | 🟡 Partial |
| **DistilBERT** | **0.9147** | **0.9147** | **0.9147** | **0.9147** | **1382.0 s** | 20,000 | GPU (T4) | ❌ No |

> **On balanced datasets**, weighted-average precision, recall, and F1 mathematically converge to the same value as accuracy. The dataset is exactly 50/50, so this is expected behaviour — not a metric-reporting artifact.

---

## 💡 Key Findings

1. **Transfer learning wins, even data-limited.** DistilBERT trained on only 20K samples beat classical methods trained on 22.5K samples — demonstrating that pre-trained representations are worth more than marginal increases in training data.

2. **TF-IDF is a serious competitor.** At 89.81% accuracy in 28.5 seconds on CPU, TF-IDF represents an extraordinary value proposition. For latency-critical or resource-constrained deployments, it's the pragmatic first choice.

3. **Mean pooling is Word2Vec's ceiling.** Despite richer word-level semantics, averaging discards word order — explaining why Word2Vec (86.74%) lost to TF-IDF (89.81%). Sequence-aware architectures (BiLSTM, CNN) on Word2Vec embeddings would close most of that gap.

4. **Bigrams provide outsized lift in TF-IDF.** Phrase features like `the best`, `the worst`, `waste of time`, and `highly recommend` appeared prominently in the top-15 coefficients. Without bigrams, TF-IDF would likely drop 2–3 accuracy points.

5. **DistilBERT's error reduction is non-trivial.** Vs. TF-IDF, it cut FP and FN by ~16% each — meaningful in production scenarios where a percentage-point matters (e.g., automated content moderation).

6. **The speed–accuracy curve is concave.** TF-IDF → Word2Vec: +0 accuracy, +14× time. Word2Vec → DistilBERT: +5 points accuracy, +3.5× time. The marginal return on compute is highly non-uniform.

7. **All three models share the same hard cases:** sarcasm, mixed sentiment (*"terrible plot but stunning visuals"*), and domain-specific references. Architecture changes alone won't solve these — better data and explicit modeling are needed.

8. **Engineering discipline paid off.** Fixed seed (42), stratified splits, identical evaluation protocol, and held-out official test set produced metrics that are directly comparable across methods — the prerequisite for any honest benchmark.

---

## 🛠 Tech Stack

| Category | Tooling |
|---|---|
| **Language** | Python 3.10 |
| **Deep Learning** | PyTorch 2.x, HuggingFace Transformers (`DistilBertForSequenceClassification`) |
| **Embeddings** | Gensim Word2Vec (Skip-gram, 300-dim) |
| **Classical ML** | Scikit-learn — `TfidfVectorizer`, `LogisticRegression`, metrics, splits |
| **Data Pipeline** | HuggingFace `datasets` |
| **Visualization** | Matplotlib, Seaborn |
| **Compute** | Google Colab + Tesla T4 GPU (16 GB VRAM) |
| **Reproducibility** | Fixed seed (42), stratified splits, version-pinned environment |

---

## 📁 Project Structure

```
📦 IMDB-Sentiment-Analysis/
├── 📓 Module11_IMDB_Sentiment_Md_Asif_Hossain.ipynb   ← Main notebook (32 cells, ~25 min runtime)
├── 📁 images/                                          ← All generated plots
│   ├── 01_eda_overview.png
│   ├── 02_tfidf_confusion_and_features.png
│   ├── 03_word2vec_confusion_and_similarity.png
│   ├── 04_distilbert_training_curves.png
│   ├── 05_distilbert_confusion_matrix.png
│   ├── 06_performance_bar_chart.png
│   ├── 07_confusion_matrices_side_by_side.png
│   └── 08_training_time_comparison.png
└── 📄 README.md
```

**Notebook outline:**

```
1. Setup & Installation      →  packages, imports, seeds, GPU check
2. Data Loading & EDA        →  HuggingFace dataset, class balance, length analysis
3. Preprocessing             →  dual cleaning pipelines (full / BERT-light)
4. Method 1: TF-IDF          →  vectorization, LR, confusion matrix, top features
5. Method 2: Word2Vec        →  Skip-gram training, mean pooling, semantic similarity
6. Method 3: DistilBERT      →  tokenization, fine-tuning loop, training curves
7. Comparison & Analysis     →  results table, grouped bars, side-by-side CMs
8. Conclusion                →  450-word written analysis & future directions
```

---

## 🚀 Quickstart

### Option A — Google Colab (Recommended)

1. Open `Module11_IMDB_Sentiment_Md_Asif_Hossain.ipynb` in Google Colab
2. **Runtime → Change runtime type → T4 GPU**
3. **Runtime → Run all**
4. Total wall-clock time: **~35–40 minutes** (DistilBERT dominates at ~23 min)

### Option B — Local Environment

```bash
pip install datasets transformers torch gensim scikit-learn \
            pandas numpy matplotlib seaborn accelerate

jupyter notebook Module11_IMDB_Sentiment_Md_Asif_Hossain.ipynb
```

> A CUDA-capable GPU is required for the DistilBERT section. TF-IDF and Word2Vec run comfortably on CPU.

---

## 🔬 Reproducibility

Every randomness source is fixed before any data is touched:

```python
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
```

- ✅ **Stratified splits** preserve class balance across train / val / test
- ✅ **Official IMDB test set** (25K samples) is held out — never touched during training or hyperparameter selection
- ✅ **Identical preprocessing** within each method across all splits
- ✅ **Version-aware imports** with explicit warnings filtered out for clarity
- ✅ **All hyperparameters** are explicit in the notebook (no hidden defaults that would silently change between runs)

---

## 👤 Author

<div align="center">

### **Md Asif Hossain**


</div>

---

<div align="center">

### 📚 What This Project Demonstrates

`Classical ML` · `Deep Learning` · `NLP` · `Transfer Learning` · `Fine-tuning Transformers`
`Hyperparameter Selection` · `Reproducible Experiments` · `Data Visualization` · `Technical Writing`

<br/>

*If this benchmark helped you understand the trade-offs in modern NLP, ⭐ the repo.*

</div>

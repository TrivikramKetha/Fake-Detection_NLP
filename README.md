# 📰 Fake News Detection using NLP & Machine Learning

A classic NLP pipeline that classifies news articles as **fake** or **real** using text preprocessing, TF-IDF features, and four machine learning classifiers. The best model, a **Linear SVM**, reaches **96.7% accuracy** and a **0.968 F1-score** on a held-out test set.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Project Workflow](#-project-workflow)
- [Results](#-results)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
- [Using the Saved Model](#-using-the-saved-model)
- [Tech Stack](#-tech-stack)
- [Limitations & Future Work](#-limitations--future-work)
- [Author](#-author)

---

## 🔍 Overview

Misinformation spreads quickly online, and manually fact-checking every article is not practical. This project builds an end-to-end text classification pipeline that:

1. Explores and profiles a large labelled news dataset
2. Cleans and normalises raw article text with NLP techniques
3. Converts text into numerical features (Bag of Words and TF-IDF)
4. Trains and compares four ML models
5. Evaluates them and saves the best one for reuse

All of the work is in a single notebook: [`Code.ipynb`](Code.ipynb).

---

## 📊 Dataset

**WELFake Dataset**, a collection of news articles labelled as fake or real.

| Property | Value |
|---|---|
| Total records | 72,134 |
| Columns | `Unnamed: 0` (index), `title`, `text`, `label` |
| Class 1 | 37,106 articles (51.4%) |
| Class 0 | 35,028 articles (48.6%) |
| Missing titles | 558 |
| Missing article texts | 39 (783 empty in total) |
| Avg. headline length | ~12 words |
| Avg. article length | ~541 words |

The classes are well balanced, so accuracy is a reliable metric here, but precision, recall, and F1 are reported as well.

> ⚠️ **Note on labels:** in this CSV, the exploratory analysis treats `label = 1` as *fake* and `label = 0` as *real*. See [Limitations](#-limitations--future-work).

---

## ⚙️ Project Workflow

### 1. Exploratory Data Analysis
- Dataset shape, data types, null values, and duplicate checks
- Class distribution plots
- Headline and article length distributions (histograms and box plots)
- Most frequent words in fake vs. real news
- Correlation between headline and article length

### 2. Text Preprocessing
Applied separately to the headline and the article body:

| Step | Description |
|---|---|
| Lowercasing | Normalises case |
| HTML removal | Strips `<tags>` |
| URL removal | Removes `http(s)://` and `www.` links |
| Special-character removal | Keeps only letters, spaces, and apostrophes |
| Whitespace cleanup | Collapses repeated spaces |
| Tokenization | Regex tokenizer that preserves contractions |
| Stop-word removal | NLTK English list, **keeping** `no`, `not`, `nor` since negations carry meaning |
| Lemmatization | WordNet lemmatizer (stemming was also tried and compared) |

The cleaned headline and body are then joined into one `combined_final` text field.

### 3. Feature Extraction
- **Bag of Words**: `CountVectorizer`, 10,000 features, unigrams
- **TF-IDF** (used for modelling): `TfidfVectorizer`, 10,000 features, unigrams and bigrams, `sublinear_tf=True`

### 4. Train / Test Split
- 80 / 20 stratified split, `random_state=42`
- 57,707 training samples and 14,427 test samples

### 5. Model Building
| Model | Key settings |
|---|---|
| Logistic Regression | `max_iter=1000` |
| Random Forest | `n_estimators=100` |
| SVM (`LinearSVC`) | `C=1.0`, `max_iter=2000` |
| XGBoost | `n_estimators=100`, `max_depth=6`, `learning_rate=0.1` |

### 6. Evaluation & Model Saving
- Accuracy, precision, recall, F1-score, and classification reports
- Confusion matrix for the best model
- The best model and the TF-IDF vectorizer are saved with `joblib`

---

## 🏆 Results

Evaluated on the 14,427-article test set:

| Model | Accuracy | Precision | Recall | F1-Score |
|---|:---:|:---:|:---:|:---:|
| **SVM (LinearSVC)** 🥇 | **0.9670** | **0.9623** | 0.9740 | **0.9681** |
| Logistic Regression | 0.9622 | 0.9585 | 0.9683 | 0.9634 |
| Random Forest | 0.9601 | 0.9497 | 0.9740 | 0.9617 |
| XGBoost | 0.9596 | 0.9456 | **0.9776** | 0.9614 |

**Takeaway:** the linear SVM is the best all-round performer. Linear models do well on high-dimensional, sparse TF-IDF features, and here they edge out the tree-based models.

---

## 📁 Repository Structure

```
Fake-News-Detection-NLP/
├── Code.ipynb                  # Full pipeline: EDA → preprocessing → modelling → evaluation
├── WELFake_Dataset.csv         # Dataset (~245 MB, see note below)
├── saved_models/
│   ├── svm_model.pkl           # Trained LinearSVC model
│   └── tfidf_vectorizer.pkl    # Fitted TF-IDF vectorizer
└── README.md
```

> 📦 **GitHub file-size limit:** `WELFake_Dataset.csv` is ~245 MB, which is over GitHub's 100 MB per-file limit. Either keep it out of the repo (add it to `.gitignore`) and link to where it can be downloaded, or track it with [Git LFS](https://git-lfs.github.com/).

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/TrivikramKetha/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Install dependencies
```bash
pip install pandas numpy matplotlib seaborn nltk scikit-learn xgboost joblib jupyter
```

### 3. Download NLTK resources
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

### 4. Run the notebook
```bash
jupyter notebook Code.ipynb
```
Make sure `WELFake_Dataset.csv` is in the same folder as the notebook.

---

## 🔮 Using the Saved Model

The saved vectorizer and model expect text preprocessed the same way as in the notebook (lowercase, remove HTML/URLs/special characters, tokenize, remove stop words, lemmatize).

```python
import re
import joblib
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

model = joblib.load("saved_models/svm_model.pkl")
tfidf = joblib.load("saved_models/tfidf_vectorizer.pkl")

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english")) - {"no", "not", "nor"}

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", "", text)                      # HTML
    text = re.sub(r"https?://\S+|www\.\S+", "", text)      # URLs
    text = re.sub(r"[^a-zA-Z\s']", "", text)               # special chars
    tokens = re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?", text)
    tokens = [t for t in tokens if t not in stop_words]
    return " ".join(lemmatizer.lemmatize(t) for t in tokens)

def predict(title, body):
    combined = preprocess(title) + " " + preprocess(body)
    features = tfidf.transform([combined.strip()])
    return int(model.predict(features)[0])   # see label note above

print(predict("Sample headline", "Sample article text goes here..."))
```

---

## 🛠️ Tech Stack

- **Language:** Python 3
- **Data & visualisation:** Pandas, NumPy, Matplotlib, Seaborn
- **NLP:** NLTK (tokenization, stop words, lemmatization, stemming)
- **ML:** scikit-learn (TF-IDF, Logistic Regression, Random Forest, LinearSVC), XGBoost
- **Persistence:** Joblib
- **Environment:** Jupyter Notebook

---

## ⚠️ Limitations & Future Work

**Limitations**
- **Label convention:** the dataset's documentation and this CSV may disagree on what `0` and `1` mean. The EDA in the notebook treats `1` as fake, while the classification reports label `0` as "Fake News". Check this before reading per-class results.
- **Duplicates and empty text:** ~8,400 articles have duplicate combined content, and several hundred have empty text. Duplicates across the train/test split can inflate scores.
- **Source bias:** models trained on one dataset may learn writing style or publisher cues rather than truthfulness, so performance on other sources may be lower.
- **Bag-of-words limits:** TF-IDF ignores deeper context, sarcasm, and factual verification.

**Future work**
- Remove duplicates before splitting and re-evaluate
- Hyperparameter tuning with cross-validation
- Word embeddings (Word2Vec, GloVe) or transformer models (BERT)
- A small web app (Streamlit or Flask) for live predictions
- Testing on an independent dataset to check generalisation

---

## 👤 Author

**Ketha Trivikram**
B.Tech, Computer Science & Engineering, Koneru Lakshmaiah University (KLU)
🔗 GitHub: [@TrivikramKetha](https://github.com/TrivikramKetha)

---

⭐ If you found this project useful, consider giving it a star!

# 📰 Fake News Detector (NLP & Machine Learning)

An end-to-end Natural Language Processing (NLP) text classification pipeline built in Python using **TF-IDF vectorization** and **Logistic Regression** to classify news articles as real or fake.

## Model Performance
Evaluated on an 80/20 train-test split (~44,900 total articles, 8,980 test samples):
* **Accuracy:** `~98.7%` (`0.99` weighted F1-score)
* **Features:** Top 10,000 English TF-IDF n-grams (`max_df=0.7`)

## Tech Stack
* **Python 3**
* **pandas** (data loading, labeling, and preprocessing)
* **scikit-learn** (`TfidfVectorizer`, `LogisticRegression`, evaluation metrics)

# 📰 Fake News Detector (NLP & Machine Learning)

An end-to-end Natural Language Processing (NLP) text classification pipeline built in Python using **TF-IDF vectorization** and **Logistic Regression** to classify news articles as real or fake.

## 📊 Model Performance
Evaluated on an 80/20 train-test split (~44,900 total articles, 8,980 test samples):
* **Accuracy:** `~98.7%` (`0.99` weighted F1-score)
* **Features:** Top 10,000 English TF-IDF n-grams (`max_df=0.7`)

## 🛠️ Tech Stack
* **Python 3**
* **pandas** (data loading, labeling, and preprocessing)
* **scikit-learn** (`TfidfVectorizer`, `LogisticRegression`, evaluation metrics)

## 🚀 How to Run Locally
1. Clone this repository:
   git clone https://github.com
2. Install dependencies:
   pip install -r requirements.txt
3. Place the Kaggle Fake.csv and True.csv dataset files in the project folder and run:
   python3 fake_news_detector.py


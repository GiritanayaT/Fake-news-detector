import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Load & Label Datasets
print("Loading datasets...")
fake_df = pd.read_csv("Fake.csv")
true_df = pd.read_csv("True.csv")

fake_df["label"] = 0  # 0 = Fake News
true_df["label"] = 1  # 1 = Real News

# Combine and shuffle
df = pd.concat([fake_df, true_df], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# 2. Clean Text (Combine title + article body)
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)  # Remove URLs
    text = re.sub(r"[^a-z\s]", "", text)               # Keep only letters & spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text

print("Cleaning text...")
df["content"] = (df["title"] + " " + df["text"]).apply(clean_text)

# 3. Train / Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    df["content"], df["label"], test_size=0.2, random_state=42
)

# 4. TF-IDF Vectorization + Logistic Regression
print("Training TF-IDF + Logistic Regression model...")
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7, max_features=10000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# 5. Evaluate Model
preds = model.predict(X_test_tfidf)
print(f"\nModel Accuracy: {accuracy_score(y_test, preds) * 100:.2f}%\n")
print("Classification Report:\n", classification_report(y_test, preds, target_names=["FAKE", "REAL"]))

# 6. Interactive Headline Tester
def predict_news(headline: str):
    cleaned = clean_text(headline)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0].max() * 100
    label = "REAL NEWS" if pred == 1 else "FAKE NEWS"
    print(f"-> Prediction: {label} ({prob:.1f}% confidence)\n")

print("=== Interactive Fake News Tester (type 'exit' to quit) ===")
while True:
    user_input = input("Enter a news headline or snippet: ")
    if user_input.strip().lower() == "exit":
        break
    if user_input.strip():
        predict_news(user_input)

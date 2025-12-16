import zipfile
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# =========================
# 1. Ekstrak Dataset
# =========================
zip_path = "dataset.zip"
extract_path = "dataset"

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

# =========================
# 2. Load Data Email
# =========================
texts = []
labels = []

for root, dirs, files in os.walk(extract_path):
    for file in files:
        file_path = os.path.join(root, file)

        if file.startswith("."):
            continue

        try:
            with open(file_path, encoding="latin-1") as f:
                content = f.read()

                if "spam_2" in root.lower():
                    texts.append(content)
                    labels.append("spam")
                elif "ham" in root.lower():
                    texts.append(content)
                    labels.append("ham")
        except:
            pass

df = pd.DataFrame({
    "text": texts,
    "label": labels
})

# =========================
# 3. Split Data (80:20)
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=42
)

# =========================
# 4. TF-IDF
# =========================
vectorizer = TfidfVectorizer(
    stop_words="english",
    lowercase=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# =========================
# 5. Naive Bayes
# =========================
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# =========================
# 6. Evaluasi
# =========================
y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

print("Jumlah Data Total :", len(df))
print("Jumlah Spam       :", sum(df["label"] == "spam"))
print("Jumlah Ham        :", sum(df["label"] == "ham"))
print("\nAkurasi Model     : {:.2f}%".format(accuracy * 100))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

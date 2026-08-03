import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.pipeline import Pipeline

from sklearn.base import BaseEstimator, TransformerMixin

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report


# --------------------------------------------------
# Load Dataset
# --------------------------------------------------

df = pd.read_csv("phishing_emails.csv")

X = df["email"]
y = df["label"]


# --------------------------------------------------
# Custom URL Feature Extractor
# --------------------------------------------------

class URLFeatures(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        features = []

        suspicious_words = [
            "verify",
            "login",
            "update",
            "bank",
            "password",
            "click",
            "urgent",
            "confirm",
            "free",
            "winner",
            "gift"
        ]

        for email in X:

            email = str(email).lower()

            urls = re.findall(r'http[s]?://\\S+', email)

            url_count = len(urls)

            digit_count = sum(c.isdigit() for c in email)

            keyword_count = sum(word in email for word in suspicious_words)

            features.append([
                url_count,
                digit_count,
                keyword_count
            ])

        return features


# --------------------------------------------------
# Combine Text + URL Features
# --------------------------------------------------

features = FeatureUnion([
    ("text", TfidfVectorizer(stop_words="english")),
    ("url", URLFeatures())
])

# --------------------------------------------------
# Build Pipeline
# --------------------------------------------------

model = Pipeline([
    ("features", features),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ))
])

# --------------------------------------------------
# Split Data
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# --------------------------------------------------
# Train
# --------------------------------------------------

model.fit(X_train, y_train)

# --------------------------------------------------
# Predict
# --------------------------------------------------

predictions = model.predict(X_test)

# --------------------------------------------------
# Accuracy
# --------------------------------------------------

accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:", accuracy)

print("\nClassification Report\n")

print(classification_report(y_test, predictions))

# --------------------------------------------------
# Confusion Matrix
# --------------------------------------------------

cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(5,4))

sns.heatmap(
    cm,
    annot=True,
    cmap="Blues",
    fmt="d",
    xticklabels=["Phishing","Safe"],
    yticklabels=["Phishing","Safe"]
)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.title("Confusion Matrix")

plt.show()


# --------------------------------------------------
# Test Custom Email
# --------------------------------------------------

while True:

    print("\nEnter Email Text (type quit to stop):")

    email = input("> ")

    if email.lower() == "quit":
        break

    prediction = model.predict([email])[0]

    print("\nPrediction:", prediction)
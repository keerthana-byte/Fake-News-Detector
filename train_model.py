import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier

# Load your dataset
df = pd.read_csv("Dataset/train.csv")

# Map labels: True → 0 (Real), False → 1 (Fake)
df['Label'] = df['Label'].map({True: 0, False: 1})

X = df['Statement']
y = df['Label']

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_vec = vectorizer.fit_transform(X)

# Train PassiveAggressive model
model = PassiveAggressiveClassifier(max_iter=1000)
model.fit(X_vec, y)

# Save vectorizer
with open("vector.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("model.pkl and vector.pkl created successfully!")

import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Sample dataset (you can replace later with real dataset)
data = {
    'message': [
        'Win money now', 'Call this number', 'Hello friend',
        'Free prize available', 'Let’s meet tomorrow',
        'Claim your reward now', 'How are you?',
        'Urgent! call now', 'Congratulations you won',
        'See you soon'
    ],
    'label': [1,1,0,1,0,1,0,1,1,0]  # 1 = Spam, 0 = Not Spam
}

df = pd.DataFrame(data)

# Split data
X = df['message']
y = df['label']

# Convert text to numbers
vectorizer = CountVectorizer()
X_transformed = vectorizer.fit_transform(X)

# Train model
model = MultinomialNB()
model.fit(X_transformed, y)

# Save model and vectorizer
pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(vectorizer, open('vectorizer.pkl', 'wb'))

print("✅ Model trained and saved!")
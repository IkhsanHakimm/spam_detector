import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
import pickle

# data old
data = pd.DataFrame({
    'text': ['Free money', 'Call me now', 'Hello, how are you?', 'You won a lottery', 'Let\'s meet up', 'congratulations 1 year special cinema for you'],
    'label': [1, 1, 0, 1, 0, 1]
 })

X = data['text']
y = data['label']

# data = pd.read_csv('mail_data.csv')

#data['label'] = data['Category'].map({'spam': 1, 'ham': 0})

# X = data['Message']
# y = data['label']

vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_vectorized, y, test_size=0.2, random_state=42)

model = MultinomialNB()
model.fit(X_train, y_train)

# Simpan model dan vectorizer
pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(vectorizer, open('vectorizer.pkl', 'wb'))

print("Model and vectorizer saved to disk.")

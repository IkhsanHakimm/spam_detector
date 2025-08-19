from flask import Flask, render_template, request, jsonify
import pickle
from sklearn.feature_extraction.text import CountVectorizer

app = Flask(__name__)


model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    email_text = request.form['email_text']
    email_vector = vectorizer.transform([email_text])
    prediction = model.predict(email_vector)
    return jsonify({'prediction': 'spam' if prediction[0] == 1 else 'bukan spam'})

if __name__ == '__main__':
    app.run(debug=True)

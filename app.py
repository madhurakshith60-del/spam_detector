from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message']
    data = vectorizer.transform([message])
    
    result = model.predict(data)
    prob = model.predict_proba(data)
    confidence = max(prob[0]) * 100

    if result[0] == 1:
        output = f"🚨 Spam ({confidence:.2f}%)"
    else:
        output = f"✅ Not Spam ({confidence:.2f}%)"

    return render_template('index.html', prediction_text=output)

if __name__ == "__main__":
    app.run(debug=True)
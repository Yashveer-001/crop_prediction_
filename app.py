from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("farmer_model.pkl")

# Label mapping (as per your dataset's encoding)
label_map = {
    0: 'Apple',
    1: 'Banana',
    2: 'Blackgram',
    3: 'Chickpea',
    4: 'Coconut',
    5: 'Coffee',
    6: 'Cotton',
    7: 'Grapes',
    8: 'Jute',
    9: 'Kidneybeans',
    10: 'Lentil',
    11: 'Maize',
    12: 'Mango',
    13: 'Mothbeans',
    14: 'Mungbean',
    15: 'Muskmelon',
    16: 'Orange',
    17: 'Papaya',
    18: 'Pigeonpeas',
    19: 'Pomegranate',
    20: 'Rice',
    21: 'Watermelon'
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        N = float(request.form['N'])
        P = float(request.form['P'])
        K = float(request.form['K'])
        temperature = float(request.form['temperature'])
        humidity = float(request.form['humidity'])
        ph = float(request.form['ph'])
        rainfall = float(request.form['rainfall'])

        # Predict using the model
        prediction = model.predict([[N, P, K, temperature, humidity, ph, rainfall]])[0]

        # Convert prediction number to crop name
        result = label_map.get(prediction, "Unknown")
        return render_template('index.html', result=result)
    except Exception as e:
        return render_template('index.html', result=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)


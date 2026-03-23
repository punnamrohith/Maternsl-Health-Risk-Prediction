import pandas as pd
import joblib

model = joblib.load('models/ExtraTrees.joblib')

sample = pd.DataFrame([{
    'Age': 25,
    'SystolicBP': 120,
    'DiastolicBP': 80,
    'BS': 90,
    'BodyTemp': 98,
    'HeartRate': 75
}])

pred = model.predict(sample)
print("Prediction:", pred)

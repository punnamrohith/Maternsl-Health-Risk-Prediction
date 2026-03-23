import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
import joblib

df = pd.read_csv('data/maternal_health.csv')

df.fillna(method='ffill', inplace=True)
df.drop_duplicates(inplace=True)

le = LabelEncoder()
df['RiskLevel'] = le.fit_transform(df['RiskLevel'])

X = df.drop('RiskLevel', axis=1)
y = df['RiskLevel']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

sm = SMOTE()
X_train, y_train = sm.fit_resample(X_train, y_train)

model = ExtraTreesClassifier()
model.fit(X_train, y_train)

joblib.dump(model, 'models/ExtraTrees.joblib')

print("Model trained")

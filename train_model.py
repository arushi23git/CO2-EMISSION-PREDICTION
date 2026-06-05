import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import joblib

# Load dataset
df = pd.read_csv("FuelConsumptionCo2.csv")

# Select important features
features = [
    'ENGINESIZE',
    'CYLINDERS',
    'FUELCONSUMPTION_COMB',
    'FUELTYPE'
]

X = df[features]
y = df['CO2EMISSIONS']

# Identify categorical + numerical columns
categorical = ['FUELTYPE']
numerical = ['ENGINESIZE', 'CYLINDERS', 'FUELCONSUMPTION_COMB']

# Preprocessing
preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(), categorical),
    ('num', 'passthrough', numerical)
])

# Model pipeline
model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor())
])

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train
model.fit(X_train, y_train)

# Evaluate
preds = model.predict(X_test)
print("R2 Score:", r2_score(y_test, preds))

# Save
joblib.dump(model, "carbon_model.pkl")
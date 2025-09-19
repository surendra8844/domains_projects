import pandas as pd
import numpy as np
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

# Load data
file = r"C:\Users\HP\Desktop\projects_own_all_domains\data\medical_care\insurance.csv"
df = pd.read_csv(file)

# Split features and target
X = df.drop("charges", axis=1)
y = df["charges"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Preprocessing
categorical_features = ['sex', 'smoker', 'region']
numerical_features = ['age', 'bmi', 'children']

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numerical_features),
    ('cat', OneHotEncoder(drop='first'), categorical_features)
])

# Custom wrapper to make Keras model compatible with sklearn
class KerasRegressorWrapper(BaseEstimator, RegressorMixin):
    def __init__(self, input_dim=None, epochs=100, batch_size=32):
        self.input_dim = input_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None

    def build_model(self):
        model = Sequential()
        model.add(Dense(64, activation='relu', input_dim=self.input_dim))
        model.add(Dropout(0.2))
        model.add(Dense(32, activation='relu'))
        model.add(Dense(1))  # Output layer for regression
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
        return model

    def fit(self, X, y):
        self.input_dim = X.shape[1]
        self.model = self.build_model()
        self.model.fit(X, y, epochs=self.epochs, batch_size=self.batch_size, verbose=0)
        return self

    def predict(self, X):
        return self.model.predict(X).flatten()

# Build pipeline
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', KerasRegressorWrapper(epochs=100, batch_size=32))
])

# Train and evaluate
start = time.time()
pipeline.fit(X_train, y_train)
end = time.time()

y_pred = pipeline.predict(X_test)

print("\n✅ ANN Regression Results")
print("-" * 40)
print(f"Training Time: {round(end - start, 2)} seconds")
print("R2 Score     :", round(r2_score(y_test, y_pred), 3))
print("MAE          :", round(mean_absolute_error(y_test, y_pred), 2))
print("RMSE         :", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))

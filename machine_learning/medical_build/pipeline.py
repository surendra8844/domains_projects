# Step 1: Import Libraries
import pandas as pd
import numpy as np
import time
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Step 2: Load the dataset
file = r"C:\Users\HP\Desktop\projects_own_all_domains\data\medical_care\insurance.csv"
df = pd.read_csv(file)

# Step 3: Define features and target
X = df.drop("charges", axis=1)
y = df["charges"]

# Step 4: Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Column categories
categorical_features = ['sex', 'smoker', 'region']
numerical_features = ['age', 'bmi', 'children']

# Step 6: Column Transformer
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numerical_features),
    ('cat', OneHotEncoder(drop='first'), categorical_features)
])

# Step 7: Define Models
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Lasso Regression": Lasso(alpha=0.1),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
}

# Step 8: Training and Evaluation with Timing
for name, model in models.items():
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', model)
    ])

    start_time = time.time()
    pipeline.fit(X_train, y_train)
    end_time = time.time()

    y_pred = pipeline.predict(X_test)

    print(f"\n{name}")
    print("-" * 40)
    print(f"Training Time: {round(end_time - start_time, 4)} seconds")
    print("R2 Score     :", round(r2_score(y_test, y_pred), 3))
    print("MAE          :", round(mean_absolute_error(y_test, y_pred), 2))
    print("RMSE         :", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))

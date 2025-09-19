# Step 1: Importing the libraries
print("Step 1: Importing libraries")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, KFold
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from xgboost import XGBRegressor

# Step 2: Load datasets
print("Step 2: Loading datasets")
train_path = r"C:\Users\HP\Desktop\projects_own_all_domains\data\weather\DailyDelhiClimateTrain.csv"
test_path = r"C:\Users\HP\Desktop\projects_own_all_domains\data\weather\DailyDelhiClimateTest.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# Step 3: Data preprocessing
print("Step 3: Preprocessing")
train_df['date'] = pd.to_datetime(train_df['date'])
test_df['date'] = pd.to_datetime(test_df['date'])

train_df.drop('date', axis=1, inplace=True)
test_df.drop('date', axis=1, inplace=True)

X_train = train_df.drop('meantemp', axis=1)
y_train = train_df['meantemp']
X_test = test_df.drop('meantemp', axis=1)
y_test = test_df['meantemp']

# Step 4: Define models
print("Step 4: Defining base models")
base_models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42),
    "KNN": KNeighborsRegressor(),
    "SVR": SVR(),
    "XGBoost": XGBRegressor(random_state=42)
}

# Step 5: Cross-Validation & Evaluation
print("Step 5: Evaluating models with Cross-Validation")
results = []
cv = KFold(n_splits=5, shuffle=True, random_state=42)

for name, model in base_models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Cross-validation R2
    cv_scores = cross_val_score(model, X_train, y_train, scoring='r2', cv=cv)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print(f"\n🔍 Model: {name}")
    print(f"➡️ MAE: {mae:.2f} | MSE: {mse:.2f} | RMSE: {rmse:.2f} | R2: {r2:.4f}")
    print(f"✅ CV R2 Mean: {cv_scores.mean():.4f} | Std: {cv_scores.std():.4f}")
    print("-" * 50)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "CV_R2": cv_scores.mean()
    })

results_df = pd.DataFrame(results).sort_values(by="CV_R2", ascending=False)
print("\n📊 Cross-Validated Model Comparison:")
print(results_df)

# Step 6: GridSearchCV for tuning best 2 models (Random Forest & XGBoost)
print("\nStep 6: Hyperparameter Tuning with GridSearchCV")

# Random Forest tuning
rf_params = {
    "n_estimators": [50, 100],
    "max_depth": [3, 5, 10]
}
rf_grid = GridSearchCV(RandomForestRegressor(random_state=42), rf_params, scoring='r2', cv=cv, n_jobs=-1)
rf_grid.fit(X_train, y_train)
best_rf = rf_grid.best_estimator_
print(f"✅ Best Random Forest Params: {rf_grid.best_params_}")

# XGBoost tuning
xgb_params = {
    "n_estimators": [50, 100],
    "learning_rate": [0.05, 0.1],
    "max_depth": [3, 5]
}
xgb_grid = GridSearchCV(XGBRegressor(random_state=42), xgb_params, scoring='r2', cv=cv, n_jobs=-1)
xgb_grid.fit(X_train, y_train)
best_xgb = xgb_grid.best_estimator_
print(f"✅ Best XGBoost Params: {xgb_grid.best_params_}")

# Step 7: Evaluate tuned models
print("\n📌 Final Evaluation of Tuned Models")

for name, model in {"Tuned Random Forest": best_rf, "Tuned XGBoost": best_xgb}.items():
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print(f"\n🔥 {name}")
    print(f"➡️ MAE: {mae:.2f} | MSE: {mse:.2f} | RMSE: {rmse:.2f} | R2: {r2:.4f}")

# Step 8: Visualization (using best tuned model)
best_model = best_xgb  # you can change to best_rf if needed
y_best_pred = best_model.predict(X_test)

plt.figure(figsize=(10, 5))
plt.plot(y_test.values, label='Actual')
plt.plot(y_best_pred, label='Predicted')
plt.title("Actual vs Predicted Mean Temperature")
plt.xlabel("Time Index")
plt.ylabel("Mean Temperature")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Step 9: Residual Plot
residuals = y_test - y_best_pred
sns.histplot(residuals, kde=True, color='green')
plt.title("Residual Distribution of Best Model")
plt.xlabel("Residual")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# Step 1: Importing the libraries
print("Step 1: Importing the libraries")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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
print("Step 3: Data Preprocessing")
train_df['date'] = pd.to_datetime(train_df['date'])
test_df['date'] = pd.to_datetime(test_df['date'])

train_df.drop('date', axis=1, inplace=True)
test_df.drop('date', axis=1, inplace=True)

print("Checking missing values:")
print(train_df.isnull().sum())
print(test_df.isnull().sum())

# Step 4: Define features and target
X_train = train_df.drop('meantemp', axis=1)
y_train = train_df['meantemp']

X_test = test_df.drop('meantemp', axis=1)
y_test = test_df['meantemp']

# Step 5: Define multiple models in a dictionary
print("Step 4: Defining regression models")
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "KNN Regressor": KNeighborsRegressor(n_neighbors=3),
    "SVR": SVR(kernel='rbf'),
    "XGBoost": XGBRegressor(n_estimators=100, random_state=42)
}

# Step 6: Training & Evaluating all models
print("Step 5: Training and evaluating models")
results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)

    print(f"\n📊 Model: {name}")
    print(f"➡️ MAE: {mae:.2f}")
    print(f"➡️ MSE: {mse:.2f}")
    print(f"➡️ RMSE: {rmse:.2f}")
    print(f"➡️ R² Score: {r2:.4f}")
    print(f"✅ Training Score: {train_score:.4f}")
    print(f"✅ Testing Score: {test_score:.4f}")
    print("="*50)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "Train_Score": train_score,
        "Test_Score": test_score
    })

# Step 7: Display model comparison
results_df = pd.DataFrame(results).sort_values(by="R2", ascending=False)
print("\n📈 Model Comparison Summary:")
print(results_df)

# Step 8: Visualize predictions of best model
best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]
y_best_pred = best_model.predict(X_test)

plt.figure(figsize=(10, 5))
plt.plot(y_test.values, label='Actual')
plt.plot(y_best_pred, label=f'Predicted - {best_model_name}')
plt.title(f"Actual vs Predicted Mean Temperature ({best_model_name})")
plt.xlabel("Time Index")
plt.ylabel("Mean Temperature")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Step 9: Residual Analysis
residuals = y_test - y_best_pred
sns.histplot(residuals, kde=True, bins=20, color='orange')
plt.title(f"Residuals Distribution - {best_model_name}")
plt.xlabel("Residual")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()



print("Step 1: Importing the Libraries")
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics

print("Step 2: Loading the File")
file = r"C:\Users\HP\Desktop\projects_own_all_domains\data\medical_care\insurance.csv"
df = pd.read_csv(file)

print("Step 3: Data Preparation")
df.info()
print("\nMissing Values:\n", df.isna().sum())

# Encode categorical columns
df[['sex', 'smoker', 'region']] = df[['sex', 'smoker', 'region']].astype('category')
encoder = LabelEncoder()
for col in ['sex', 'smoker', 'region']:
    df[col] = encoder.fit_transform(df[col])

print("\nData types after encoding:\n", df.dtypes)

# Correlation Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap='cool')
plt.title("Feature Correlation")
plt.show()

# Features & Target
X = df.drop('charges', axis=1)
y = df['charges']
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# -----------------------------------
# Step 4: Model Training & Evaluation
# -----------------------------------

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=0.5),
    "Lasso Regression": Lasso(alpha=0.2)
}

print("\nModel Evaluation:\n")
for name, model in models.items():
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    print(f"{name}")
    print("R2 Score:", round(metrics.r2_score(y_test, y_pred), 3))
    print("MAE:", round(metrics.mean_absolute_error(y_test, y_pred), 2))
    print("RMSE:", round(np.sqrt(metrics.mean_squared_error(y_test, y_pred)), 2))
    print("-" * 40)

# -----------------------------------
# Step 5: Random Forest Regressor
# -----------------------------------
rf = RandomForestRegressor(n_estimators=100, criterion='squared_error',
                           random_state=1, n_jobs=-1)
rf.fit(x_train, y_train)

train_pred = rf.predict(x_train)
test_pred = rf.predict(x_test)

print("\nRandom Forest Performance")
print("Train MSE: %.2f" % metrics.mean_squared_error(y_train, train_pred))
print("Test MSE: %.2f" % metrics.mean_squared_error(y_test, test_pred))
print("Train R2: %.3f" % metrics.r2_score(y_train, train_pred))
print("Test R2: %.3f" % metrics.r2_score(y_test, test_pred))

# Residual Plot
plt.figure(figsize=(8, 6))
plt.scatter(train_pred, train_pred - y_train, c='gray', alpha=0.5, label='Train Residuals')
plt.scatter(test_pred, test_pred - y_test, c='blue', alpha=0.6, label='Test Residuals')
plt.axhline(y=0, color='red', linestyle='--')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title('Residual Plot')
plt.legend()
plt.show()

# -----------------------------------
# Step 6: Feature Importance
# -----------------------------------
importances = rf.feature_importances_
std = np.std([tree.feature_importances_ for tree in rf.estimators_], axis=0)
indices = np.argsort(importances)[::-1]
feature_names = X.columns

print("\nFeature Importance Ranking:")
for idx in indices:
    print(f"{feature_names[idx]}: {importances[idx]:.4f}")

plt.figure(figsize=(8, 6))
plt.title("Feature Importances")
plt.bar([feature_names[i] for i in indices], importances[indices], yerr=std[indices], color="skyblue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# -----------------------------------
# Step 7: Polynomial Regression
# -----------------------------------
X_poly = df.drop(['charges', 'sex', 'region'], axis=1)
y_poly = df['charges']

poly_features = PolynomialFeatures(degree=2)
X_poly_transformed = poly_features.fit_transform(X_poly)

x_train, x_test, y_train, y_test = train_test_split(X_poly_transformed, y_poly, test_size=0.2, random_state=0)

pol_reg = LinearRegression()
pol_reg.fit(x_train, y_train)

y_pred = pol_reg.predict(x_test)

print("\nPolynomial Regression (Degree=2)")
print("R2 Score:", round(pol_reg.score(x_test, y_test), 3))
print("MAE:", round(metrics.mean_absolute_error(y_test, y_pred), 2))
print("RMSE:", round(np.sqrt(metrics.mean_squared_error(y_test, y_pred)), 2))

# Comparing Actual vs Predicted
results_df = pd.DataFrame({'Actual': y_test.values, 'Predicted': y_pred})
print("\nSample Predictions:\n", results_df.head())

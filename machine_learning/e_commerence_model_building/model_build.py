print("Step 1: Importing Libraries")

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import time
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# Step 2: Load Dataset
print("Step 2: Loading the dataset")
file_path = r"C:\Users\HP\Desktop\projects_own_all_domains\data\e-commerence\cleaned_data\cleaned_data.csv"
df = pd.read_csv(file_path)

# Step 3: Initial Data Preparation
print("Step 3: Data preparation")
df.info()

# Encode categorical columns
df['user_name'] = df['user_name'].astype('category').cat.codes

label_encoder = LabelEncoder()
df['country'] = label_encoder.fit_transform(df['country'])
df['product_category'] = label_encoder.fit_transform(df['product_category'])
df['payment_method'] = label_encoder.fit_transform(df['payment_method'])

# Drop columns that will not be used in modeling
X = df.drop(['product_category', 'hour', 'minute', 'seconds', 'transaction_id'], axis=1)
y = df['product_category']

# Step 4: Split the dataset
print("Step 4: Splitting the dataset")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=3)

# Step 5: Apply StandardScaler on all numeric columns
scaler = StandardScaler()
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Fit and transform only on numeric columns
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

# Step 6: Model Definitions
print("Step 5: Model creations")
log_reg = LogisticRegression(solver='lbfgs', max_iter=5000)
svc = SVC()
tree = DecisionTreeClassifier(max_depth=10, min_samples_leaf=10)
random_forest = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=10)
xgb = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
lgb = LGBMClassifier()

models = [log_reg, svc, tree, random_forest, xgb, lgb]

# Step 7: Feature Importance using Random Forest
print("Step 6: Feature importance from Random Forest")
random_forest.fit(X, y)
importances = random_forest.feature_importances_

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

print("\nAll Feature Importances:")
print(feature_importance)

# Threshold for feature selection
threshold = 0.01
useful = feature_importance[feature_importance['Importance'] >= threshold]
not_useful = feature_importance[feature_importance['Importance'] < threshold]

print("\n✅ Useful Features:")
print(useful)

print("\n❌ Not Useful Features:")
print(not_useful)

# Step 8: Model Training and Evaluation
print("Step 7: Model training and evaluation")
for model in models:
    model_name = model.__class__.__name__
    print(f"\nTraining: {model_name}")
    model.fit(X_train, y_train)
    print(f"✅ {model_name} Training Score: {model.score(X_train, y_train):.4f}")
    print(f"✅ {model_name} Testing Score: {model.score(X_test, y_test):.4f}")

    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))

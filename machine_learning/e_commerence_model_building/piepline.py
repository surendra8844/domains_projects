print("step 1: importing the librares")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.impute import SimpleImputer


print("step 2: loading the dataset")

# 1. Load the dataset
raw_file = r"C:\Users\HP\Desktop\projects_own_all_domains\data\e-commerence\raw_data\ecommerce_transactions.csv"
df = pd.read_csv(raw_file)  # Change the path if needed

print("step 3 : baasic info dataset")

# 2. Basic Info
print(df.info())
print(df.describe())
print(df.head())

print("step spl : converastion data time some columns")
# 3. Convert Transaction_Date to datetime
df['Transaction_Date'] = pd.to_datetime(df['Transaction_Date'], errors='coerce')

print("step 4: featuring columns opration" )

# 4. Feature Engineering
df['Transaction_Year'] = df['Transaction_Date'].dt.year
df['Transaction_Month'] = df['Transaction_Date'].dt.month
df['Transaction_Day'] = df['Transaction_Date'].dt.day
df['User_Name_Length'] = df['User_Name'].apply(len)


# 5. Drop irrelevant columns
df.drop(['Transaction_ID', 'User_Name', 'Transaction_Date'], axis=1, inplace=True)

print("step 5: data praption")
# 6. Define features and target (for example, predict Product_Category)
X = df.drop("Product_Category", axis=1)
y = df["Product_Category"]

print("step 6: splitting the dataset")
# 7. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("step 7: diving the object and numeric columns")
# 8. Identify column types
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

print("step 8: preprocesing piepline")
# 9. Preprocessing Pipelines
numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_pipeline, numerical_cols),
    ("cat", categorical_pipeline, categorical_cols)
])

print("step 9: final piepline")
# 10. Final Pipeline with Model
model_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
])


print("step 10  : model fitting")
# 11. Fit the pipeline
model_pipeline.fit(X_train, y_train)


print("step 11 : predict and evalute")
# 12. Predict and Evaluate
y_pred = model_pipeline.predict(X_test)
print(classification_report(y_test, y_pred))

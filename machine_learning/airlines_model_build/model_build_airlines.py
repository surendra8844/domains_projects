print("step 1: importing the libraries")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

print("step 2: loading the datset")

file = r"C:\Users\HP\Desktop\projects_own_all_domains\data\airlines\Airlines Reviews and Rating.csv\Airlines Reviews and Rating.csv"

df = pd.read_csv(file)

print("step 3: data prepation")

df.info()
print(df.isna().sum())
print(df.dtypes)
print(df.head().T)
print(df.head())


# Drop columns not needed for modeling
df.drop(['Users Reviews', 'Aircraft Type', 'Route', 'Date Flown'], axis=1, inplace=True)

# Encode target
df['Recommended'] = df['Recommended'].map({'yes': 1, 'no': 0})

# Label Encoding for remaining object columns
label_encoders = {}
for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# Impute any missing values with median (if not already done)
imputer = SimpleImputer(strategy='median')
df[df.columns] = imputer.fit_transform(df)

# Split dataset
X = df.drop('Recommended', axis=1)
y = df['Recommended']

print("step 4: splitting the datset")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier()
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"🔹 {name}")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))
    print("="*50)


import matplotlib.pyplot as plt

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc

# Plotting
plt.figure(figsize=(8, 5))
plt.bar(results.keys(), results.values(), color='skyblue')
plt.ylabel("Accuracy")
plt.title("Model Comparison")
plt.xticks(rotation=30)
plt.ylim(0, 1)
plt.show()


from sklearn.model_selection import cross_val_score
from sklearn.metrics import make_scorer, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier










models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier()
}

from sklearn.model_selection import cross_val_score

for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    print(f"🔹 {name}")
    print(f"Cross-Validation Scores: {scores}")
    print(f"Mean Accuracy: {scores.mean():.4f}")
    print(f"Standard Deviation: {scores.std():.4f}")
    print("="*50)


import matplotlib.pyplot as plt

cv_results = {}

for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    cv_results[name] = scores.mean()

plt.figure(figsize=(8, 5))
plt.bar(cv_results.keys(), cv_results.values(), color='lightgreen')
plt.title("Cross-Validation Accuracy Comparison (5-Fold)")
plt.ylabel("Mean Accuracy")
plt.xticks(rotation=30)
plt.ylim(0.6, 1.0)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()


from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

# Define your models and parameter grids
models_params = {
    "Logistic Regression": {
        "model": LogisticRegression(max_iter=1000),
        "params": {
            "C": [0.01, 0.1, 1, 10],
            "solver": ["liblinear", "lbfgs"]
        }
    },
    "Decision Tree": {
        "model": DecisionTreeClassifier(),
        "params": {
            "max_depth": [None, 5, 10, 20],
            "min_samples_split": [2, 5, 10],
            "criterion": ["gini", "entropy"]
        }
    },
    "Random Forest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            "n_estimators": [50, 100],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5]
        }
    },
    "SVM": {
        "model": SVC(),
        "params": {
            "C": [0.1, 1, 10],
            "kernel": ["linear", "rbf"],
            "gamma": ["scale", "auto"]
        }
    },
    "KNN": {
        "model": KNeighborsClassifier(),
        "params": {
            "n_neighbors": [3, 5, 7, 9],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan"]
        }
    }
}

# Store results
best_models = {}

# Loop through each model and apply GridSearchCV
from sklearn.model_selection import train_test_split

# Split your data (recommended to avoid overfitting on CV)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

for name, mp in models_params.items():
    print(f"\n🔍 Running GridSearchCV for: {name}")
    grid = GridSearchCV(mp["model"], mp["params"], cv=5, scoring="accuracy", n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)

    print(f"✅ Best Parameters for {name}: {grid.best_params_}")
    print(f"✅ Best Cross-Validation Accuracy: {grid.best_score_:.4f}")

    best_models[name] = grid.best_estimator_

# Optionally, test the best model from each on the test set
from sklearn.metrics import accuracy_score

print("\n📊 Test Accuracy of Best Models:")
for name, model in best_models.items():
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name}: {acc:.4f}")



import matplotlib.pyplot as plt

# Store test accuracies
test_accuracies = {}

for name, model in best_models.items():
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    test_accuracies[name] = acc

# Plotting
plt.figure(figsize=(10, 6))
plt.bar(test_accuracies.keys(), test_accuracies.values(), color='skyblue')
plt.ylabel("Test Accuracy")
plt.title("📈 Accuracy Comparison of Best Models (Test Set)")
plt.xticks(rotation=45)
plt.ylim(0, 1)
for i, acc in enumerate(test_accuracies.values()):
    plt.text(i, acc + 0.01, f"{acc:.2f}", ha='center')
plt.tight_layout()
plt.show()

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

for name, model in best_models.items():
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap='Blues')
    plt.title(f"Confusion Matrix: {name}")
    plt.show()

from sklearn.metrics import classification_report

for name, model in best_models.items():
    y_pred = model.predict(X_test)
    print(f"\n📋 Classification Report for {name}:\n")
    print(classification_report(y_test, y_pred))


import pandas as pd
import numpy as np

# Assuming X is a DataFrame and not a NumPy array
feature_names = X.columns

# Plot feature importance for Random Forest
rf_model = best_models["Random Forest"]
importances = rf_model.feature_importances_

# Create DataFrame for plotting
feat_imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=False)

# Plot
plt.figure(figsize=(10, 6))
plt.barh(feat_imp_df['Feature'], feat_imp_df['Importance'], color='lightgreen')
plt.gca().invert_yaxis()
plt.title('🎯 Feature Importance - Random Forest')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.show()


# Plot feature importance (coefficients) for Logistic Regression
log_model = best_models["Logistic Regression"]
coefs = log_model.coef_[0]

coef_df = pd.DataFrame({'Feature': feature_names, 'Coefficient': coefs})
coef_df['Abs_Coefficient'] = np.abs(coef_df['Coefficient'])
coef_df = coef_df.sort_values(by='Abs_Coefficient', ascending=False)

plt.figure(figsize=(10, 6))
plt.barh(coef_df['Feature'], coef_df['Coefficient'], color='orange')
plt.gca().invert_yaxis()
plt.title('📌 Feature Coefficients - Logistic Regression')
plt.xlabel('Coefficient Value')
plt.tight_layout()
plt.show()



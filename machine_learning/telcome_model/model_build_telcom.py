print("step 1: importing the libraries")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
import matplotlib.pyplot as plt
import seaborn as sns

# Suppressing warnings
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, recall_score, precision_score, accuracy_score
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

# General Style Settings
sns.set_style("whitegrid")  # Light grid background
sns.set_palette("viridis")  # Color palette
plt.rcParams["figure.figsize"] = (8, 4)  # Default figure size
plt.rcParams["axes.labelsize"] = 12  # Axis label size
plt.rcParams["axes.titlesize"] = 14  # Title size
plt.rcParams["xtick.labelsize"] = 11  # X-axis tick label size
plt.rcParams["ytick.labelsize"] = 11  # Y-axis tick label size
plt.rcParams["legend.fontsize"] = 11  # Legend font size
plt.rcParams["axes.edgecolor"] = "black"  # Border color of the plot
plt.rcParams["grid.alpha"] = 0.5  # Grid line transparency

def customize_plot(title="", xlabel="", ylabel=""):
    """
    Customizes the plot by adding a title, x-axis label, y-axis label,
    and setting grid and rotation properties.
    """
    plt.title(title, fontsize=14, fontweight="bold", color="darkblue")  # Set title
    plt.xlabel(xlabel, fontsize=12, fontweight="bold")  # Set x-axis label
    plt.ylabel(ylabel, fontsize=12, fontweight="bold")  # Set y-axis label
    plt.xticks(rotation=45)  # Rotate x-axis labels for better readability
    plt.grid(True, linestyle="--", alpha=0.6)  # Add dashed grid lines


print("step 2: loading the datset")
file = r"C:\Users\HP\Desktop\projects_own_all_domains\data\telcome\WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(file)

df.info()

print(df.sample(10))

print(df.isna().sum())
print(df.shape)
print(df.columns)

print(df.describe().T)
print(df.duplicated().sum())

print("step : data manipulation")

df = df.drop("customerID", axis=1)
print(df[df["TotalCharges"] == ' '])

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print(df[df["TotalCharges"] == ' '])
print(df.dtypes)

df['TotalCharges'] = df['TotalCharges'].replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=['TotalCharges'])

print(df.head())


def outliers(df):

    for col in df.select_dtypes(include='number').columns:

        Q1 = df[col].quantile(0.25)

        Q3 = df[col].quantile(0.75)

        IQR = Q3 - Q1

        outliers = df[(df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR))]

        print(f"{col} - Outliers:")
        print(f"Number of Outliers: {outliers.shape[0]}")
        print(outliers[[col]])
        print("---------------------------")

outliers(df)

print(df[df["tenure"] == 0])
print(df.isnull().sum())

print("data visaulation")

def plot_numeric_distributions(df):

    # Select only numeric columns
    numeric_cols = df.select_dtypes(include=['number']).columns

    # Set up the size of the plot grid
    num_cols = len(numeric_cols)
    num_rows = (num_cols // 3) + 1  # 3 plots per row

    # Create a figure with subplots
    plt.figure(figsize=(15, 5 * num_rows))
    # Loop through each numeric column and create a distribution plot
    for i, col in enumerate(numeric_cols, 1):
        plt.subplot(num_rows, 3, i)
        sns.histplot(df[col], kde=True, color='blue', bins=30)
        plt.title(f'Distribution of {col}', fontsize=12)
        plt.xlabel(col)
        plt.ylabel('Frequency')

    # Adjust layout and show the plots
    plt.tight_layout()
    plt.show()

plot_numeric_distributions(df)




def plot_categorical_barcharts(df, max_unique=30):
    # Select categorical columns with less than 15 unique values
    categorical_columns = [
        col for col in df.select_dtypes(include=['object', 'category']).columns
        if df[col].nunique() < max_unique
    ]

    # Get the number of selected categorical columns
    num_columns = len(categorical_columns)
    # If no suitable columns are found, print a warning and exit
    if num_columns == 0:
        print(f"No categorical columns with less than {max_unique} unique values.")
        return
        # Determine the number of rows and columns for the plot layout
    num_rows = math.ceil(num_columns / 3)
    num_cols = min(3, num_columns)
    # Create a grid for subplots
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, num_rows * 5))
    axes = axes.flatten()

    for i, col in enumerate(categorical_columns):
        # Plot bar chart for each categorical column
        df[col].value_counts().plot.bar(
            ax=axes[i],
            color='lightblue',
            edgecolor='black'
        )
        axes[i].set_title(f'Distribution of {col}')
        axes[i].set_ylabel('Count')
        axes[i].set_xlabel('Categories')
        # Remove any extra subplots if the number of columns is not a perfect multiple of 3
    for j in range(i + 1, len(axes)):
      fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()

plot_categorical_barcharts(df, max_unique=30)



df.boxplot()
plt.show()



plt.figure(figsize=(8, 6))
sns.countplot(x='Churn', data=df, palette='Set2')

# Başlık ve etiketler
plt.title('Churn Hedef Sütununun Dağılımı', fontsize=14)
plt.xlabel('Churn Durumu', fontsize=12)
plt.ylabel('Müşteri Sayısı', fontsize=12)

# Grafiği göster
plt.show()



sns.countplot(x='gender', data=df)
plt.show()


sns.countplot(x='PaymentMethod', hue='Churn', data=df)
plt.show()

sns.countplot(x='Contract', hue='Churn', data=df)
plt.show()


fig, axes = plt.subplots(1, 2, figsize=(12, 5))


sns.boxplot(x='Churn', y='MonthlyCharges', data=df, ax=axes[0])
axes[0].set_title("Churn vs MonthlyCharges")


sns.boxplot(x='Churn', y='TotalCharges', data=df, ax=axes[1])
axes[1].set_title("Churn vs TotalCharges")

plt.tight_layout()
plt.show()


plt.figure(figsize=(10, 6))
sns.heatmap(df.select_dtypes(include=['number']).corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Matrix of Telco Customer Churn Dataset")
plt.show()


# Plot tenure distribution for churned and non-churned customers
sns.histplot(df[df['Churn'] == 'Yes']['tenure'], color="red", label="Churn", kde=True)
sns.histplot(df[df['Churn'] == 'No']['tenure'], color="blue", label="Not Churn", kde=True)
# Add legend and title
plt.legend()
plt.title("Tenure Distribution (Churn vs. Non-Churn Customers)")

# Show the plot
plt.show()


pd.crosstab(df['StreamingTV'], df['Churn']).plot(kind='bar', stacked=True)
plt.title("StreamingTV VS Churn ")
plt.show()


print(df.columns)
print("data preprocessing")

df.Churn = df.Churn.map({'Yes': 1, 'No': 0})

X = df.drop("Churn", axis=1)
y = df.Churn

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)


# Define columns for different encoding strategies
binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
ordinal_cols = ['Contract', 'InternetService']
nominal_cols = ['MultipleLines', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                'TechSupport', 'StreamingTV', 'StreamingMovies', 'PaymentMethod']
numeric_cols = ['MonthlyCharges', 'TotalCharges', 'tenure']

# Define ordinal categories for ordered encoding
ordinal_mapping = [['Month-to-month', 'One year', 'Two year'],
                   ['No', 'DSL', 'Fiber optic']]
# Define transformers
binary_transformer = OneHotEncoder(drop='if_binary')  # Automatically encodes binary as 0/1
ordinal_transformer = OrdinalEncoder(categories=ordinal_mapping)
nominal_transformer = OneHotEncoder(drop='first')  # Drop first to avoid dummy variable trap
numeric_transformer = StandardScaler()  # Apply StandardScaler to numeric columns
# Apply transformations using ColumnTransformer
preprocessor = ColumnTransformer([
    ('binary', binary_transformer, binary_cols),
    ('ordinal', ordinal_transformer, ordinal_cols),
    ('nominal', nominal_transformer, nominal_cols),
    ('numeric', numeric_transformer, numeric_cols),
], remainder='passthrough')  # Keep any extra columns if needed

X_train_transformed = preprocessor.fit_transform(X_train)
X_test_transformed = preprocessor.transform(X_test)


print(pd.DataFrame(X_train_transformed).head())

print(pd.DataFrame(X_train_transformed).isnull().sum())


def eval_metric(model, X_train, y_train, X_test, y_test):
    y_train_pred = model.predict(X_train)
    y_pred = model.predict(X_test)
    print("Test_Set")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    print()
    print("Train_Set")
    print(confusion_matrix(y_train, y_train_pred))
    print(classification_report(y_train, y_train_pred))



logistic_vanilla = LogisticRegression(class_weight='balanced', random_state=42)
logistic_vanilla.fit(X_train_transformed , y_train)


eval_metric(logistic_vanilla, X_train_transformed, y_train, X_test_transformed, y_test)

model = LogisticRegression(class_weight='balanced', random_state=42)


param_grid = {
    'C': [0.1, 1, 4, 10],  # C değeri genişletildi
    'penalty': ['l1', 'l2'],  # Hem l1 hem l2 kullanılıyor
    'solver': ['liblinear', 'lbfgs'],  # Uyumlu solver'lar
    'max_iter': [100,200, 500]  # Daha fazla iterasyon denendi
}

cv = StratifiedKFold(n_splits=10)


logistic_grid = GridSearchCV(estimator=model,
                             param_grid=param_grid,
                             cv=cv,
                             scoring='recall_weighted',
                             n_jobs=-1,
                             refit=True,
                             return_train_score=True)


logistic_grid.fit(X_train_transformed, y_train)

eval_metric(logistic_grid, X_train_transformed, y_train, X_test_transformed, y_test)
print(logistic_grid.best_params_)

y_pred_test = logistic_grid.predict(X_test_transformed)
y_pred_train = logistic_grid.predict(X_train_transformed)

logistic_grid_model_accuracy_test = accuracy_score(y_test, y_pred_test)
logistic_grid_model_accuracy_train = accuracy_score(y_train, y_pred_train)
logistic_grid_model_f1_test = f1_score(y_test, y_pred_test, average='macro')
logistic_grid_model_f1_train = f1_score(y_train, y_pred_train, average='macro')

print(logistic_grid_model_accuracy_test,
      logistic_grid_model_accuracy_train,
      logistic_grid_model_f1_test,
      logistic_grid_model_f1_train)


svc_vanilla = SVC(class_weight='balanced',random_state=42).fit(X_train_transformed,y_train)
eval_metric(svc_vanilla, X_train_transformed, y_train, X_test_transformed, y_test)



param_grid = {
    'C': [0.01, 0.1, 0.5, 1],
    'kernel': ['linear', 'rbf', 'sigmoid', 'poly'],
    'gamma': ["scale", "auto", 0.1, 1],
    'degree': [1, 2, 3]
}
cv = StratifiedKFold(n_splits = 10)

svm_grid = GridSearchCV(svc_vanilla, param_grid, n_jobs=-1)

svm_grid.fit(X_train_transformed,y_train)

eval_metric(svm_grid, X_train_transformed, y_train, X_test_transformed, y_test)

print(svm_grid.best_params_)
y_pred_test = svm_grid.predict(X_test_transformed)
y_pred_train = svm_grid.predict(X_train_transformed)

svm_grid_model_accuracy_test = accuracy_score(y_test, y_pred_test)
svm_grid_model_accuracy_train = accuracy_score(y_train, y_pred_train)

svm_grid_model_f1_test = f1_score(y_test, y_pred_test, average='macro')
svm_grid_model_f1_train = f1_score(y_train, y_pred_train, average='macro')

print(svm_grid_model_accuracy_test,
      svm_grid_model_accuracy_train,
      svm_grid_model_f1_test,
      svm_grid_model_f1_train)

light_vanilla =LGBMClassifier(random_state=42).fit(X_train_transformed,y_train)
eval_metric(light_vanilla, X_train_transformed, y_train, X_test_transformed, y_test)


param_grid = {
    'learning_rate': [0.01,  0.1],
    'n_estimators': [100, 200],
    'max_depth': [3, 5],
    "num_leaves": [8, 32],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 0.9]
}
cv = StratifiedKFold(n_splits = 10)

light_grid = GridSearchCV(estimator=light_vanilla,
                          param_grid=param_grid,
                          scoring='recall_weighted',
                          cv=cv,
                          n_jobs = -1,
                          return_train_score=True).fit(X_train_transformed,y_train)

eval_metric(light_grid, X_train_transformed, y_train, X_test_transformed, y_test)

print(light_grid.best_params_)

y_pred_test = light_grid.predict(X_test_transformed)
y_pred_train = light_grid.predict(X_train_transformed)

light_grid_model_accuracy_test = accuracy_score(y_test, y_pred_test)
light_grid_model_accuracy_train = accuracy_score(y_train, y_pred_train)
light_grid_model_f1_test = f1_score(y_test, y_pred_test, average='macro')
light_grid_model_f1_train = f1_score(y_train, y_pred_train, average='macro')

print(light_grid_model_accuracy_test, light_grid_model_accuracy_train, light_grid_model_f1_test, light_grid_model_f1_train)

grad_vanilla = GradientBoostingClassifier(random_state=42).fit(X_train_transformed,y_train)

eval_metric(grad_vanilla, X_train_transformed, y_train, X_test_transformed, y_test)

param_grid = {
    "subsample": [0.5, 0.8],
    "max_features": [None, 2, 3],
    "learning_rate": [0.1, 0.5],
    'max_depth': [3, 5]
}

cv = StratifiedKFold(n_splits = 10)

grad_grid = GridSearchCV(grad_vanilla, param_grid, scoring= "recall_weighted").fit(X_train_transformed,y_train)

eval_metric(grad_grid, X_train_transformed, y_train, X_test_transformed, y_test)

print(grad_grid.best_params_)

y_pred_test = grad_grid.predict(X_test_transformed)
y_pred_train = grad_grid.predict(X_train_transformed)

grad_grid_model_accuracy_test = accuracy_score(y_test, y_pred_test)
grad_grid_model_accuracy_train = accuracy_score(y_train, y_pred_train)

grad_grid_model_f1_test = f1_score(y_test, y_pred_test, average='macro')
grad_grid_model_f1_train = f1_score(y_train, y_pred_train, average='macro')

print(grad_grid_model_accuracy_test, grad_grid_model_accuracy_train, grad_grid_model_f1_test, grad_grid_model_f1_train)

xgb_vanilla = XGBClassifier(class_weight='balanced',random_state = 42).fit(X_train_transformed,y_train)

eval_metric(xgb_vanilla, X_train_transformed, y_train, X_test_transformed, y_test)
param_grid = {
    "n_estimators": [100, 300, 500],
    "max_depth": [3, 5, 6],
    "learning_rate": [0.01, 0.1, 0.3],
    "subsample": [0.7, 1],
    "colsample_bytree": [0.7, 1],
    "gamma": [0, 0.1, 0.2],
    "reg_lambda": [0.1, 1],
}


cv = StratifiedKFold(n_splits = 10)

xgb_vanilla = XGBClassifier(class_weight='balanced')
xgb_grid_model = GridSearchCV(xgb_vanilla, param_grid=param_grid, cv=cv, scoring="f1_weighted", n_jobs=-1, refit=True, verbose=2).fit(X_train_transformed, y_train)
eval_metric(xgb_grid_model,X_train_transformed, y_train, X_test_transformed, y_test)


print(xgb_grid_model.best_params_)

y_pred_test = xgb_grid_model.predict(X_test_transformed)
y_pred_train = xgb_grid_model.predict(X_train_transformed)

xgb_grid_model_accuracy_test = accuracy_score(y_test, y_pred_test)
xgb_grid_model_accuracy_train = accuracy_score(y_train, y_pred_train)

xgb_grid_model_f1_test = f1_score(y_test, y_pred_test, average='macro')
xgb_grid_model_f1_train = f1_score(y_train, y_pred_train, average='macro')


print(xgb_grid_model_accuracy_test, xgb_grid_model_accuracy_train,xgb_grid_model_f1_test, xgb_grid_model_f1_train)

compare = pd.DataFrame({
    "Model": ["Logistic Regression", "SVM", "LightGBM","Gradient Boosting",  "XGBoost"],
    "Accuracy": [logistic_grid_model_accuracy_test, svm_grid_model_accuracy_test, light_grid_model_accuracy_test,
                 grad_grid_model_accuracy_test, xgb_grid_model_accuracy_test]
})

compare = compare.sort_values(by="Accuracy", ascending=False)

plt.figure(figsize=(12, 4))
ax = sns.barplot(x="Accuracy", y="Model", data=compare, palette="viridis")

for p in ax.patches:
    ax.annotate(f"{p.get_width():.3f}",
                (p.get_x() + p.get_width(), p.get_y() + p.get_height()/2),
                xytext=(5, 0), textcoords='offset points', ha="left", va="center", size=12, color='black')

plt.title("Comparison of Model Performance Based on Test Accuracy", size=16, weight='bold')
plt.xlabel('Test Accuracy', size=14)
plt.ylabel('Models', size=14)

plt.tight_layout()
plt.show()


compare = pd.DataFrame({
    "Model": ["Logistic Regression", "SVM", "LightGBM","Gradient Boosting",  "XGBoost"],
    "Accuracy": [logistic_grid_model_f1_test, svm_grid_model_f1_test, light_grid_model_f1_test,
                 grad_grid_model_f1_test, xgb_grid_model_f1_test]
})

compare = compare.sort_values(by="Accuracy", ascending=False)


plt.figure(figsize=(12, 4))
ax = sns.barplot(x="Accuracy", y="Model", data=compare, palette="viridis")


for p in ax.patches:
    ax.annotate(f"{p.get_width():.3f}",
                (p.get_x() + p.get_width(), p.get_y() + p.get_height()/2),
                xytext=(5, 0), textcoords='offset points', ha="left", va="center", size=12, color='black')

plt.title("Comparison of Model Performance Based on Test Accuracy", size=16, weight='bold')
plt.xlabel('Test Accuracy', size=14)
plt.ylabel('Models', size=14)


plt.tight_layout()
plt.show()

new_feature_names = preprocessor.get_feature_names_out()


print(f"Updated Feature names count: {len(new_feature_names)}")

xgb_model = XGBClassifier(colsample_bytree=0.7,
    gamma=0.2,
    learning_rate=0.1,
    max_depth=3,
    n_estimators=100,
    reg_lambda=1,
    subsample=0.7,
    random_state=42)
xgb_model.fit(X_train_transformed, y_train)

importances = xgb_model.feature_importances_


feat_importance_df = pd.DataFrame({
    "Feature": new_feature_names,
    "Importance": importances
})

feat_importance_df = feat_importance_df.sort_values(by="Importance", ascending=False)


plt.figure(figsize=(12, 10))
plt.barh(feat_importance_df["Feature"], feat_importance_df["Importance"], color='royalblue')
plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.title("Feature Importance - XGBoost")
plt.gca().invert_yaxis()
plt.show()

X_1 = df[['Contract', 'InternetService', 'PaymentMethod', 'TotalCharges', 'tenure',
        'OnlineSecurity', 'StreamingTV', 'PaperlessBilling', 'StreamingMovies', 'MultipleLines']]
y_1 = df.Churn
# Define columns for different encoding strategies
binary_cols_1 = ['PaperlessBilling']
ordinal_cols_1 = ['Contract', 'InternetService']
nominal_cols_1 = ['MultipleLines', 'OnlineSecurity', 'StreamingTV', 'StreamingMovies', 'PaymentMethod']
numeric_cols_1 = ['TotalCharges', 'tenure']
# Define ordinal categories for ordered encoding (only for 'Contract' column)
ordinal_mapping_1 = [['Month-to-month', 'One year', 'Two year'],
                   ['No', 'DSL', 'Fiber optic']]  # List of categories for ordinal encoding


# Define transformers
binary_transformer_1 = OneHotEncoder(drop='if_binary')  # Automatically encodes binary as 0/1
ordinal_transformer_1 = OrdinalEncoder(categories=ordinal_mapping_1)
nominal_transformer_1 = OneHotEncoder(drop='first')  # Drop first to avoid dummy variable trap
numeric_transformer_1 = StandardScaler()  # Apply StandardScaler to numeric columns


# Apply transformations using ColumnTransformer
preprocessor = ColumnTransformer([
    ('binary', binary_transformer_1, binary_cols_1),
    ('ordinal', ordinal_transformer_1, ordinal_cols_1),
    ('nominal', nominal_transformer_1, nominal_cols_1),
    ('numeric', numeric_transformer_1, numeric_cols_1),
], remainder='passthrough')  # Keep any extra columns if needed
# Train-test split
X_train_1, X_test_1, y_train_1, y_test_1 = train_test_split(X_1, y_1, test_size=0.20, stratify=y, random_state=42)

# Apply transformations
X_train_transformed_1 = preprocessor.fit_transform(X_train_1)
X_test_transformed_1 = preprocessor.transform(X_test_1)


param_grid = {
    "n_estimators": [100, 300, 500],
    "max_depth": [3, 5, 6],
    "learning_rate": [0.01, 0.1, 0.3],
    "subsample": [0.7, 1],
    "colsample_bytree": [0.7, 1],
    "gamma": [0, 0.1, 0.2],
    "reg_lambda": [0.1, 1],
}

cv = StratifiedKFold(n_splits = 10)

xgb_vanilla = XGBClassifier(class_weight='balanced')

xgb_grid_model_1 = GridSearchCV(xgb_vanilla, param_grid=param_grid, cv=cv, scoring="f1_weighted", n_jobs=-1, refit=True, verbose=2).fit(X_train_transformed_1, y_train_1)

eval_metric(xgb_grid_model_1 ,X_train_transformed_1, y_train_1, X_test_transformed_1, y_test_1)

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV

# Define the hyperparameter grid for Gradient Boosting
param_grid = {
    "subsample": [0.5, 0.8],
    "max_features": [None, 2, 3],
    "learning_rate": [0.1, 0.5],
    'max_depth': [3, 5]
}

cv = StratifiedKFold(n_splits=10)


gb_vanilla = GradientBoostingClassifier()


gb_grid_model_1 = GridSearchCV(gb_vanilla, param_grid, scoring= "recall_weighted").fit(X_train_transformed_1, y_train_1)

print(gb_grid_model_1.best_params_)

eval_metric(gb_grid_model_1 ,X_train_transformed_1, y_train_1, X_test_transformed_1, y_test_1)

model = GradientBoostingClassifier(learning_rate=0.1,
                                         max_depth=3,
                                         max_features='log2',
                                         min_samples_leaf=2,
                                         min_samples_split=2,
                                         n_estimators=100,
                                         subsample=1,
                                         random_state=42)
# Final model pipeline
final_model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', model)
])

final_model.fit(X_1, y_1)


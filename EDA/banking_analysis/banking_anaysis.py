# Step 1: Importing Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Step 2: Loading the Dataset
file = r"C:\Users\HP\Desktop\projects_own_all_domains\data\banking\Churn_Modelling.csv"
df = pd.read_csv(file)

# Step 3: Dataset Info
print("Dataset Info:")
print(df.info())
print("\nSummary Statistics:\n", df.describe())
print("\nMissing Values:\n", df.isnull().sum())
print("\nData Types:\n", df.dtypes)

# Optional: Drop irrelevant identifier columns
df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1, inplace=True)

# Step 4: Univariate Analysis
plt.figure(figsize=(6, 4))
df['Age'].hist(color='skyblue', edgecolor='black')
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.grid(True)
plt.show()

plt.figure(figsize=(6, 4))
sns.boxplot(x=df['Balance'], color='lightgreen')
plt.title('Balance Boxplot')
plt.show()

plt.figure(figsize=(6, 4))
sns.kdeplot(df['CreditScore'], fill=True, color='purple')
plt.title('Credit Score Density')
plt.xlabel('Credit Score')
plt.show()

# Step 5: Bivariate Analysis
plt.figure(figsize=(6, 4))
sns.countplot(x='Gender', hue='Exited', data=df)
plt.title('Churn Rate by Gender')
plt.show()

plt.figure(figsize=(6, 4))
sns.barplot(x='Geography', y='Exited', data=df)
plt.title('Average Churn Rate by Geography')
plt.show()

plt.figure(figsize=(6, 4))
sns.boxplot(x='Exited', y='CreditScore', data=df)
plt.title('Credit Score vs Churn')
plt.show()

plt.figure(figsize=(6, 4))
sns.scatterplot(x='Age', y='Balance', hue='Exited', data=df)
plt.title('Age vs Balance with Churn Highlight')
plt.show()

# Step 6: Correlation Heatmap
plt.figure(figsize=(10, 8))
numeric_df = df.select_dtypes(include=[np.number])  # filter numeric columns only
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', linewidths=0.5)
plt.title("Correlation Heatmap (Numeric Features Only)")
plt.show()

# Step 7: Pairplot (Selective)
sns.pairplot(df[['Age', 'CreditScore', 'Balance', 'Exited']], hue='Exited')
plt.suptitle("Pairplot of Key Features", y=1.02)
plt.show()

# Step 8: Check Duplicates and Class Balance
print("\nDuplicate Records:", df.duplicated().sum())
print("\nChurn Value Counts:\n", df['Exited'].value_counts(normalize=True))

# Step 9: Feature Importance using Random Forest
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Encode categorical columns
df_encoded = df.copy()
label_enc = LabelEncoder()
df_encoded['Gender'] = label_enc.fit_transform(df_encoded['Gender'])
df_encoded['Geography'] = label_enc.fit_transform(df_encoded['Geography'])

X = df_encoded.drop('Exited', axis=1)
y = df_encoded['Exited']

rf = RandomForestClassifier(random_state=42)
rf.fit(X, y)

plt.figure(figsize=(10, 5))
pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).plot(kind='bar', color='orange')
plt.title("Feature Importance (Random Forest)")
plt.show()

# Step 10: Chi-Square Test (Categorical Feature)
from scipy.stats import chi2_contingency

ct = pd.crosstab(df['Gender'], df['Exited'])
chi2, p, dof, ex = chi2_contingency(ct)
print("\nChi-square Test between Gender and Exited:")
print("Chi2 value:", chi2)
print("P-value:", p)

# Step 11: Classification Metrics (optional, if model available)
# from sklearn.metrics import classification_report, confusion_matrix
# print(confusion_matrix(y_true, y_pred))
# print(classification_report(y_true, y_pred))




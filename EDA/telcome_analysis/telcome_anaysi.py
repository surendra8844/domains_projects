print("step 1: importing the libraries")

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


print("step 2: loading the datsset")

file = r"C:\Users\HP\Desktop\projects_own_all_domains\data\telcome\WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(file)

print("step 3: data overview")

df.info()

print(df.isna().sum())


# Convert TotalCharges to numeric (there may be spaces or non-numeric values)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Check for nulls created during conversion
print(df['TotalCharges'].isnull().sum())

# Drop rows with missing TotalCharges
df = df[df['TotalCharges'].notnull()]
df.reset_index(drop=True, inplace=True)


# Churn Distribution
sns.countplot(x='Churn', data=df)
plt.title('Churn Distribution')
plt.xlabel('Churn')
plt.ylabel('Count')
plt.show()

#Gender vs Churn
sns.countplot(x='gender', hue='Churn', data=df)
plt.title('Churn by Gender')
plt.show()

# Senior Citizen vs Churn
sns.countplot(x='SeniorCitizen', hue='Churn', data=df)
plt.title('Churn by Senior Citizen')
plt.xticks([0, 1], ['No', 'Yes'])
plt.show()

#Tenure Distribution by Churn
plt.figure(figsize=(10, 5))
sns.histplot(data=df, x='tenure', hue='Churn', bins=30, kde=True, palette='husl')
plt.title('Tenure vs Churn')
plt.show()


#Monthly Charges Distribution
plt.figure(figsize=(10, 5))
sns.kdeplot(data=df, x='MonthlyCharges', hue='Churn', fill=True)
plt.title('Monthly Charges Distribution by Churn')
plt.show()


#Contract Type vs Churn


sns.countplot(x='Contract', hue='Churn', data=df)
plt.title('Contract Type vs Churn')
plt.xticks(rotation=15)
plt.show()


#Internet Service vs Churn
sns.countplot(x='InternetService', hue='Churn', data=df)
plt.title('Internet Service vs Churn')
plt.show()


## Drop 'customerID' — not useful for analysis
df.drop('customerID', axis=1, inplace=True)

# Convert 'TotalCharges' to numeric (handle possible errors)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Drop rows with missing values
df.dropna(inplace=True)

# Convert 'Churn' to numeric for correlation analysis
df['Churn'] = df['Churn'].map({'No': 0, 'Yes': 1})

# Now select only numeric columns for correlation
numeric_df = df.select_dtypes(include=['int64', 'float64'])

# Plot correlation heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()


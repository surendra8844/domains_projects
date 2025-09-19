print("step 1: importing the libraries")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("step 2: loading the datset")
file = r"C:\Users\HP\Desktop\projects_own_all_domains\data\airlines\Airlines Reviews and Rating.csv\Airlines Reviews and Rating.csv"

df = pd.read_csv(file)

print("step 3: data overview")

df.info()
print(df.isna().sum())
print(df.head())
print(df.dtypes)
print(df.describe())


# Handling Missing Values
# Check missing values
missing_values = df.isnull().sum().sort_values(ascending=False)

# Drop columns with too many missing values
df.drop(['Wifi & Connectivity'], axis=1, inplace=True)

# Impute categorical columns with mode
cat_cols = ['Aircraft Type', 'Country', 'Type_of_Travellers', 'Route', 'Seat_Types', 'Date Flown']
for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Impute numerical columns with median
num_cols = ['Seat Comfort', 'Cabin Staff Service', 'Ground Service', 'Food & Beverages', 'Inflight Entertainment']
for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

print(df.isna().sum())
print(df.dtypes)

# Encode Categorical Columns

# Encode 'Recommended' to binary
df['Recommended'] = df['Recommended'].map({'yes': 1, 'no': 0})

# Encode 'Type_of_Travellers' and 'Seat_Types'
df = pd.get_dummies(df, columns=['Type_of_Travellers', 'Seat_Types', 'Country'], drop_first=True)

print(df.head())
print(df.dtypes)


#: Univariate Analysis (Visualize Distributions)

import seaborn as sns
import matplotlib.pyplot as plt

# Countplot for Recommended
sns.countplot(x='Recommended', data=df)
plt.title("Recommendation Distribution")
plt.show()

# Histograms for numeric features
num_features = ['Seat Comfort', 'Cabin Staff Service', 'Ground Service',
                'Food & Beverages', 'Inflight Entertainment', 'Value For Money']

df[num_features].hist(bins=20, figsize=(12, 8), grid=False)
plt.suptitle("Distribution of Numeric Features", fontsize=16)
plt.show()


# Bivariate Analysis (Relationship with Recommendation)

# Boxplots of features vs Recommended
for col in num_features:
    plt.figure(figsize=(6, 4))
    sns.boxplot(x='Recommended', y=col, data=df)
    plt.title(f"{col} vs Recommendation")
    plt.show()


#Correlation Analysis
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

#: Advanced Visualization (Optional)
# Pairplot (if dataset is not too large)
sns.pairplot(df[['Seat Comfort', 'Cabin Staff Service', 'Food & Beverages', 'Value For Money', 'Recommended']],
             hue='Recommended', palette='Set2')
plt.show()


#Group-Based Insights
# Avg rating by seat type
df.groupby('Seat_Types_Business class')['Value For Money'].mean()

# Avg rating by traveler type
df.groupby('Type_of_Travellers_Solo Leisure')['Recommended'].mean()

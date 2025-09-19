print("step 1: importing the libraries")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("step 2: loading the dataset")

file = r"C:\Users\HP\Desktop\projects_own_all_domains\data\medical_care\insurance.csv"

df = pd.read_csv(file)

print("step 3: data prepation")
df.info()
print(df.isna().sum())

# no missing values

print(df.shape)
print(df.describe())
print(df.dtypes)


sns.set(style='whitegrid')
f, ax = plt.subplots(1,1, figsize=(12, 8))
ax = sns.distplot(df['charges'], kde = True, color = 'c')
plt.title('Distribution of Charges')
plt.show()


f, ax = plt.subplots(1, 1, figsize=(12, 8))
ax = sns.distplot(np.log10(df['charges']), kde = True, color = 'r' )
plt.show()


charges = df.groupby('region')['charges'].sum().sort_values(ascending=True)

plt.figure(figsize=(8, 6))
sns.barplot(x=charges.values, y=charges.index, palette='Blues')
plt.title('Total Charges by Region')
plt.xlabel('Total Charges')
plt.ylabel('Region')
plt.show()

f, ax = plt.subplots(1, 1, figsize=(12, 8))
ax = sns.barplot(x='region', y='charges', hue='sex', data=df, palette='cool')
plt.show()


f, ax = plt.subplots(1,1, figsize=(12,8))
ax = sns.barplot(x = 'region', y = 'charges',
                 hue='smoker', data=df, palette='Reds_r')
plt.show()


f, ax = plt.subplots(1, 1, figsize=(12, 8))
ax = sns.barplot(x='region', y='charges', hue='children', data=df, palette='Set1')
plt.show()


ax = sns.lmplot(x = 'age', y = 'charges', data=df, hue='smoker', palette='Set1')
ax = sns.lmplot(x = 'bmi', y = 'charges', data=df, hue='smoker', palette='Set2')
ax = sns.lmplot(x = 'children', y = 'charges', data=df, hue='smoker', palette='Set3')
plt.show()



f, ax = plt.subplots(1, 1, figsize=(10, 10))
ax = sns.violinplot(x = 'children', y = 'charges', data=df,
                 orient='v', hue='smoker', palette='inferno')
plt.show()




print("ecommerence transaction analaysis")

print("step 1: importing the libraries of this analysis")

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("step 2: loading the file ")

raw_file = r"C:\Users\HP\Desktop\projects_own_all_domains\data\e-commerence\raw_data\ecommerce_transactions.csv"

df = pd.read_csv(raw_file)


print("step 3: analsis")

print(df)

df.info()

print(df.columns[df.isna().any()])

# no missing values

# anaysis

print(df.columns)

d = {
    'Transaction_ID'     : "transaction_id",
    'User_Name'          : "user_name",
    'Age'                : "age",
    'Country'            : "country",
    'Product_Category'   : "product_category",
    'Purchase_Amount'    : "purchase_amount",
    'Payment_Method'     : "payment_method",
    'Transaction_Date'   : "transaction_date"
}

df2 = df.rename(columns = d)

print(df2)

df2['transaction_date'] = pd.to_datetime(df2['transaction_date'])

print(df2.dtypes)

print(df2.product_category.unique())
print(df2.payment_method.unique())
print(df2.age.unique())
print(df2.country.unique())
print(df2.purchase_amount.nunique())
print(df2.size)

print(df2['transaction_date'].dt.year)
print(df2['transaction_date'].dt.month)
print(df2['transaction_date'].dt.hour)
print(df2['transaction_date'].dt.minute)
print(df2['transaction_date'].dt.second)
print(df2['transaction_date'].dt.date)

df2['year'] = df2['transaction_date'].dt.year
df2['month'] = df2['transaction_date'].dt.month
df2['date'] = df2['transaction_date'].dt.date
df2['hour'] = df2['transaction_date'].dt.hour
df2['minute'] = df2['transaction_date'].dt.minute
df2['seconds'] = df2['transaction_date'].dt.second
df2['date'] = pd.to_datetime(df2['date'])
df2.info()

# visalu data

#Top 10 Product Categories by Total Purchase Amount

top_products = df2.groupby('product_category')['purchase_amount'].sum().sort_values(ascending=False).head(10)

plt.figure(figsize=(10, 6))
top_products.plot(kind='barh', color='skyblue')
plt.title('Top 10 Product Categories by Total Revenue')
plt.xlabel('Total Purchase Amount')
plt.ylabel('Product Category')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

#Total Revenue by Country

country_sales = df2.groupby('country')['purchase_amount'].sum().sort_values(ascending=False)

plt.figure(figsize=(12, 6))
country_sales.plot(kind='bar', color='salmon')
plt.title('Total Revenue by Country')
plt.ylabel('Total Purchase Amount')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#Purchase Amount by Payment Method

payment_data = df2.groupby('payment_method')['purchase_amount'].sum().sort_values()

plt.figure(figsize=(8, 5))
payment_data.plot(kind='barh', color='orange')
plt.title('Total Purchase Amount by Payment Method')
plt.xlabel('Purchase Amount')
plt.tight_layout()
plt.show()

#Monthly Revenue Trend

monthly_sales = df2.groupby(['year', 'month'])['purchase_amount'].sum().reset_index()
monthly_sales['year_month'] = pd.to_datetime(monthly_sales[['year', 'month']].assign(day=1))

plt.figure(figsize=(10, 5))
plt.plot(monthly_sales['year_month'], monthly_sales['purchase_amount'], marker='o')
plt.title('Monthly Revenue Trend')
plt.xlabel('Date')
plt.ylabel('Total Purchase')
plt.grid(True)
plt.tight_layout()
plt.show()

#Transactions by Hour (Customer Activity Time)

plt.figure(figsize=(10, 5))
df2['hour'].value_counts().sort_index().plot(kind='bar', color='lightgreen')
plt.title('Number of Transactions by Hour')
plt.xlabel('Hour of Day')
plt.ylabel('Transaction Count')
plt.tight_layout()
plt.show()

#Heatmap: Hour vs Day of Week

df2['day_of_week'] = df2['transaction_date'].dt.day_name()
pivot_table = df2.pivot_table(index='hour', columns='day_of_week', values='transaction_id', aggfunc='count')

plt.figure(figsize=(12, 6))
sns.heatmap(pivot_table, cmap='YlOrRd', linecolor='white', linewidths=0.5, annot=True, fmt='.0f')
plt.title('Transaction Volume: Hour vs Day of Week')
plt.tight_layout()
plt.show()

# Most Sold Products (Frequency)

sns.countplot(data=df2, x='product_category', order=df2['product_category'].value_counts().index)
plt.xticks(rotation=45)
plt.title('Most Purchased Product Categories')
plt.tight_layout()
plt.show()

#Highest Revenue Generating Products

product_revenue = df2.groupby('product_category')['purchase_amount'].sum().sort_values(ascending=False)
product_revenue.plot(kind='barh', figsize=(10,6), color='lightblue')
plt.title('Product Categories by Revenue')
plt.xlabel('Total Revenue')
plt.tight_layout()
plt.show()

#Time Analysis (When people are buying)

# Revenue Over Time (Month-wise)

monthly = df2.groupby(['year', 'month'])['purchase_amount'].sum().reset_index()
monthly['date'] = pd.to_datetime(monthly[['year', 'month']].assign(day=1))

plt.plot(monthly['date'], monthly['purchase_amount'], marker='o')
plt.title('Monthly Revenue Trend')
plt.xlabel('Month')
plt.ylabel('Total Revenue')
plt.grid(True)
plt.tight_layout()
plt.show()


#Active Hours (Transaction Counts by Hour)

df2['hour'].value_counts().sort_index().plot(kind='bar', figsize=(8,4), color='orange')
plt.title('Transactions by Hour')
plt.xlabel('Hour of Day')
plt.ylabel('Number of Transactions')
plt.tight_layout()
plt.show()


#. Geographic Analysis (Where people are buying from)
# Revenue by Country


country_sales = df2.groupby('country')['purchase_amount'].sum().sort_values(ascending=False)
country_sales.plot(kind='bar', figsize=(12,6), color='lightgreen')
plt.title('Total Revenue by Country')
plt.ylabel('Revenue')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


#Behavioral Analysis (How they are buying)
# Preferred Payment Methods

sns.countplot(data=df2, x='payment_method', order=df2['payment_method'].value_counts().index)
plt.title('Payment Methods Used')
plt.tight_layout()
plt.show()

#Revenue by Age Group (Optional Binning)

df2['age_group'] = pd.cut(df2['age'], bins=[15, 25, 35, 50, 70], labels=['15-25', '26-35', '36-50', '51-70'])
df2.groupby('age_group')['purchase_amount'].mean().plot(kind='bar', color='purple')
plt.title('Avg Purchase Amount by Age Group')
plt.xlabel('Age Group')
plt.ylabel('Average Purchase')
plt.tight_layout()
plt.show()

df2.info()

# Drop multiple columns at once
columns_to_drop = ['transaction_date', 'date','day_of_week','age_group']
df2.drop(columns=columns_to_drop, inplace=True)



cleaned_data = r"C:\Users\HP\Desktop\projects_own_all_domains\data\e-commerence\cleaned_data\cleaned_data.csv"
df2.to_csv(cleaned_data, index=False)
print("File saved:", os.path.exists(cleaned_data))

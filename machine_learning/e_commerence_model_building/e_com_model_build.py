print("this ecom model build")

print("step 1: importing the libraries")

import time
import pandas as pd
import  numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import  LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

print("step 2: loading the data")

clean_data =  r"C:\Users\HP\Desktop\projects_own_all_domains\data\e-commerence\cleaned_data\cleaned_data.csv"

df = pd.read_csv(clean_data)

print(df)

df.info()

print(df['country'].unique())

print(df['product_category'].unique())
print(df['payment_method'].unique())

encoder = OneHotEncoder()

df['country'] = encoder.fit_transform(df[['country']])

print(df['country'])


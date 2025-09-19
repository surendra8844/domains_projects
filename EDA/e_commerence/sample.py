import pandas as pd

raw_file = r"C:\Users\HP\Desktop\projects_own_all_domains\data\e-commerence\raw_data\ecommerce_transactions.csv"

df1 = pd.read_csv(raw_file)
print("this is raw file")

df1.info()
print()

claen_file  = r"C:\Users\HP\Desktop\projects_own_all_domains\data\e-commerence\cleaned_data\cleaned_data.csv"
df2 = pd.read_csv(claen_file)
print("this i clean file")
df2.info()
import pandas as pd

file = r"C:\Users\HP\Desktop\projects_own_all_domains\deep_learning\data\full_scale_data\COVID-19_Radiography_Dataset\COVID.metadata.xlsx"

file1 = r"C:\Users\HP\Desktop\projects_own_all_domains\deep_learning\data\full_scale_data\COVID-19_Radiography_Dataset\Lung_Opacity.metadata.xlsx"

file2 = r"C:\Users\HP\Desktop\projects_own_all_domains\deep_learning\data\full_scale_data\COVID-19_Radiography_Dataset\Normal.metadata.xlsx"

file3 = r"C:\Users\HP\Desktop\projects_own_all_domains\deep_learning\data\full_scale_data\COVID-19_Radiography_Dataset\Viral Pneumonia.metadata.xlsx"

df = pd.read_excel(file)
df.info()

df1 = pd.read_excel(file1)
df1.info()

df2 = pd.read_excel(file2)
df2.info()

df3 = pd.read_excel(file3)
df3.info()

print(df.head())
print(df1.head())
print(df2.head())
print(df3.head())
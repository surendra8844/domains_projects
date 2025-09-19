print("step 1: importing the libraries")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

# For time series modeling
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings("ignore")


print("step 2: loadin the dataset")

file = r"C:\Users\HP\Desktop\projects_own_all_domains\data\weather\DailyDelhiClimateTrain.csv"

df = pd.read_csv(file)
df.info()
print()
print(df.info())
print(df.head())

# Convert 'date' column to datetime
df['date'] = pd.to_datetime(df['date'])

# Set date as index
df.set_index('date', inplace=True)

# Check for missing values
print(df.isnull().sum())

# Basic statistics
print(df.describe().T)

# Correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# Distribution of each feature
df.hist(figsize=(12, 8), bins=20)
plt.tight_layout()
plt.show()


# Time Series Visualization
# Line plots for time series variables
plt.figure(figsize=(14, 6))
plt.plot(df.index, df['meantemp'], label='Mean Temp')
plt.plot(df.index, df['humidity'], label='Humidity')
plt.plot(df.index, df['wind_speed'], label='Wind Speed')
plt.plot(df.index, df['meanpressure'], label='Pressure')
plt.legend()
plt.title('Weather Variables Over Time')
plt.xlabel('Date')
plt.ylabel('Value')
plt.grid(True)
plt.show()


#Time Series Decomposition

result = seasonal_decompose(df['meantemp'], model='additive', period=365)
result.plot()
plt.suptitle("Seasonal Decomposition of Mean Temperature", fontsize=16)
plt.show()


#Stationarity Check (ADF Test)

def adf_test(series):
    result = adfuller(series.dropna())
    print('ADF Statistic:', result[0])
    print('p-value:', result[1])
    if result[1] < 0.05:
        print("Series is stationary")
    else:
        print("Series is non-stationary")

adf_test(df['meantemp'])


#Differencing to Make Stationary (if needed)

df['meantemp_diff'] = df['meantemp'] - df['meantemp'].shift(1)
adf_test(df['meantemp_diff'])



#ARIMA Modeling (Example for Temperature)


# Train-test split
train = df['meantemp'][:-100]
test = df['meantemp'][-100:]

model = ARIMA(train, order=(5, 1, 0))
model_fit = model.fit()
forecast = model_fit.forecast(steps=100)

# Plot
plt.figure(figsize=(12, 5))
plt.plot(train.index, train, label='Train')
plt.plot(test.index, test, label='Test')
plt.plot(test.index, forecast, label='Forecast')
plt.legend()
plt.title('ARIMA Forecast for Mean Temperature')
plt.show()

# Evaluate
print("MSE:", mean_squared_error(test, forecast))

# Interactive Visualization (Optional with Plotly)
fig = px.line(df, x=df.index, y=['meantemp', 'humidity', 'wind_speed', 'meanpressure'], title='Interactive Weather Variables')
fig.show()

# Monthly and Yearly Trends

df['month'] = df.index.month
df['year'] = df.index.year

# Monthly average temperature
monthly_avg_temp = df.groupby('month')['meantemp'].mean()

plt.figure(figsize=(10,5))
sns.lineplot(x=monthly_avg_temp.index, y=monthly_avg_temp.values)
plt.title("Average Monthly Temperature")
plt.xlabel("Month")
plt.ylabel("Mean Temperature")
plt.grid(True)
plt.show()

#Boxplots for Seasonal Trends
plt.figure(figsize=(12,6))
sns.boxplot(x='month', y='meantemp', data=df)
plt.title("Monthly Temperature Distribution")
plt.xlabel("Month")
plt.ylabel("Temperature")
plt.show()

#Rolling Averages (Moving Average Smoothing)
df['temp_rolling'] = df['meantemp'].rolling(window=30).mean()

plt.figure(figsize=(14,6))
plt.plot(df['meantemp'], label='Original')
plt.plot(df['temp_rolling'], label='30-day Rolling Mean', color='red')
plt.legend()
plt.title("30-day Moving Average of Temperature")
plt.show()

#Autocorrelation and Partial Autocorrelation
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

plot_acf(df['meantemp'].dropna(), lags=50)
plt.show()

plot_pacf(df['meantemp'].dropna(), lags=50)
plt.show()

#Heatmaps of Average Values
pivot_table = df.pivot_table(values='meantemp', index='year', columns='month', aggfunc='mean')
plt.figure(figsize=(12,6))
sns.heatmap(pivot_table, annot=True, fmt=".1f", cmap="coolwarm")
plt.title("Yearly-Monthly Mean Temperature Heatmap")
plt.show()

# Correlation with Lag (Lag Plots)

from pandas.plotting import lag_plot

plt.figure(figsize=(6,6))
lag_plot(df['meantemp'])
plt.title("Lag Plot of Mean Temperature")
plt.show()

# Anomaly Detection (Z-score Method)
from scipy.stats import zscore

df['zscore'] = zscore(df['meantemp'])
anomalies = df[df['zscore'].abs() > 3]

plt.figure(figsize=(14,6))
plt.plot(df['meantemp'], label='Temperature')
plt.scatter(anomalies.index, anomalies['meantemp'], color='red', label='Anomalies')
plt.legend()
plt.title("Temperature Anomaly Detection")
plt.show()

#Multivariate Relationships (Pairplot)
sns.pairplot(df[['meantemp', 'humidity', 'wind_speed', 'meanpressure']])
plt.suptitle("Multivariate Pairwise Relationships", y=1.02)
plt.show()

# Clustering (KMeans)


from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

features = ['meantemp', 'humidity', 'wind_speed', 'meanpressure']
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df[features])

kmeans = KMeans(n_clusters=4, random_state=42)
df['cluster'] = kmeans.fit_predict(scaled_data)

# Visualize clusters by temperature and humidity
sns.scatterplot(data=df, x='meantemp', y='humidity', hue='cluster', palette='Set2')
plt.title("Weather Clusters")
plt.show()


# Export Reports
from ydata_profiling import ProfileReport
profile = ProfileReport(df.reset_index(), title="Weather Data Report", explorative=True)
profile.to_file("weather_analysis_report.html")

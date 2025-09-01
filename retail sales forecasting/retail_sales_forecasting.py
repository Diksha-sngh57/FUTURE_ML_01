

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import zipfile
import os
filepath = '/content/retail-sales-dataset'
with zipfile.ZipFile(filepath, 'r') as zip_ref:
    zip_ref.extractall('/content')

os.listdir('/content')

df = pd.read_csv('/content/retail_sales_dataset.csv')
display(df.head())
display(df.info())

df['Date'] = pd.to_datetime(df['Date'])
prophet_df = pd.DataFrame()
prophet_df['ds'] = df['Date']
prophet_df['y'] = df['Total Amount']
display(prophet_df.head())

from sklearn.model_selection import train_test_split

sklearn_df = df.copy()
sklearn_df['Date_numeric'] = (sklearn_df['Date'] - sklearn_df['Date'].min()).dt.days

features = ['Age', 'Quantity', 'Price per Unit', 'Date_numeric']
target = 'Total Amount'

X = sklearn_df[features]
y = sklearn_df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training set shape (X_train, y_train):", X_train.shape, y_train.shape)
print("Testing set shape (X_test, y_test):", X_test.shape, y_test.shape)

from prophet import Prophet

model = Prophet()
model.fit(prophet_df)

future = model.make_future_dataframe(periods=365)
forecast = model.predict(future)
display(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].head())

from sklearn.linear_model import LinearRegression

linear_regression_model = LinearRegression()
linear_regression_model.fit(X_train, y_train)

y_pred = linear_regression_model.predict(X_test)

from sklearn.metrics import mean_absolute_error, mean_squared_error

# Evaluate scikit-learn model
mae_sklearn = mean_absolute_error(y_test, y_pred)
rmse_sklearn = np.sqrt(mean_squared_error(y_test, y_pred))
print(f'Scikit-learn Model MAE: {mae_sklearn:.2f}')
print(f'Scikit-learn Model RMSE: {rmse_sklearn:.2f}')

# Prepare Prophet data for evaluation
prophet_eval_df = pd.merge(prophet_df, forecast[['ds', 'yhat']], on='ds')
prophet_eval_df.dropna(inplace=True)

# Evaluate Prophet model
mae_prophet = mean_absolute_error(prophet_eval_df['y'], prophet_eval_df['yhat'])
rmse_prophet = np.sqrt(mean_squared_error(prophet_eval_df['y'], prophet_eval_df['yhat']))
print(f'Prophet Model MAE: {mae_prophet:.2f}')
print(f'Prophet Model RMSE: {rmse_prophet:.2f}')

# Create a time series plot of the original 'Total Amount' data from prophet_df
plt.figure(figsize=(12, 6))
plt.plot(prophet_df['ds'], prophet_df['y'], label='Actual Data (Prophet)', alpha=0.7)

# Add Prophet model's predictions and uncertainty intervals
plt.plot(forecast['ds'], forecast['yhat'], label='Prophet Forecast', color='orange')
plt.fill_between(forecast['ds'], forecast['yhat_lower'], forecast['yhat_upper'], color='orange', alpha=0.2, label='Prophet Uncertainty Interval')

# Create a DataFrame for scikit-learn test set predictions
sklearn_test_results = pd.DataFrame({
    'Date': sklearn_df.loc[X_test.index, 'Date'],
    'Total Amount': y_test,
    'y_pred': y_pred
})
sklearn_test_results = sklearn_test_results.sort_values(by='Date') # Sort by date for proper plotting

# Add scikit-learn actual test data points and predictions
plt.scatter(sklearn_test_results['Date'], sklearn_test_results['Total Amount'], label='Actual Data (Scikit-learn Test)', color='red', alpha=0.6, s=10)
plt.plot(sklearn_test_results['Date'], sklearn_test_results['y_pred'], label='Scikit-learn Predictions', color='green', linestyle='--')


# Add labels and title
plt.xlabel("Date")
plt.ylabel("Total Amount")
plt.title("Retail Sales Forecast and Predictions")
plt.legend()
plt.grid(True)
plt.show()
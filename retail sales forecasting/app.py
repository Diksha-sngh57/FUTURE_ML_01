import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from prophet import Prophet
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Streamlit app title
st.title("Retail Sales Forecasting App")

# Load the data (assuming the CSV is in the same directory)
@st.cache_data
def load_data():
    df = pd.read_csv('retail_sales_dataset.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    return df

df = load_data()

# Display data head and info
st.subheader("Data Preview")
st.dataframe(df.head())
st.write("Data Info:")
st.text(df.info(verbose=False, buf=None))  # Use text to display info as string

# Prepare Prophet data
prophet_df = pd.DataFrame()
prophet_df['ds'] = df['Date']
prophet_df['y'] = df['Total Amount']

# Display Prophet data head
st.subheader("Prophet Data Preview")
st.dataframe(prophet_df.head())

# Prepare sklearn data
sklearn_df = df.copy()
sklearn_df['Date_numeric'] = (sklearn_df['Date'] - sklearn_df['Date'].min()).dt.days
features = ['Age', 'Quantity', 'Price per Unit', 'Date_numeric']
target = 'Total Amount'
X = sklearn_df[features]
y = sklearn_df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

st.write("Training set shape (X_train, y_train):", X_train.shape, y_train.shape)
st.write("Testing set shape (X_test, y_test):", X_test.shape, y_test.shape)

# Train Prophet model
st.subheader("Training Models")
model = Prophet()
model.fit(prophet_df)

# Make future dataframe and forecast
future = model.make_future_dataframe(periods=365)
forecast = model.predict(future)

# Display forecast head
st.subheader("Prophet Forecast Preview")
st.dataframe(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].head())

# Train Linear Regression model
linear_regression_model = LinearRegression()
linear_regression_model.fit(X_train, y_train)
y_pred = linear_regression_model.predict(X_test)

# Evaluate sklearn model
mae_sklearn = mean_absolute_error(y_test, y_pred)
rmse_sklearn = np.sqrt(mean_squared_error(y_test, y_pred))
st.subheader("Model Evaluations")
st.write(f'Scikit-learn Model MAE: {mae_sklearn:.2f}')
st.write(f'Scikit-learn Model RMSE: {rmse_sklearn:.2f}')

# Evaluate Prophet model
prophet_eval_df = pd.merge(prophet_df, forecast[['ds', 'yhat']], on='ds')
prophet_eval_df.dropna(inplace=True)
mae_prophet = mean_absolute_error(prophet_eval_df['y'], prophet_eval_df['yhat'])
rmse_prophet = np.sqrt(mean_squared_error(prophet_eval_df['y'], prophet_eval_df['yhat']))
st.write(f'Prophet Model MAE: {mae_prophet:.2f}')
st.write(f'Prophet Model RMSE: {rmse_prophet:.2f}')

# Plotting
st.subheader("Retail Sales Forecast and Predictions Plot")
fig = plt.figure(figsize=(12, 6))
plt.plot(prophet_df['ds'], prophet_df['y'], label='Actual Data (Prophet)', alpha=0.7)
plt.plot(forecast['ds'], forecast['yhat'], label='Prophet Forecast', color='orange')
plt.fill_between(forecast['ds'], forecast['yhat_lower'], forecast['yhat_upper'], color='orange', alpha=0.2, label='Prophet Uncertainty Interval')

# sklearn test results
sklearn_test_results = pd.DataFrame({
    'Date': sklearn_df.loc[X_test.index, 'Date'],
    'Total Amount': y_test,
    'y_pred': y_pred
})
sklearn_test_results = sklearn_test_results.sort_values(by='Date')
plt.scatter(sklearn_test_results['Date'], sklearn_test_results['Total Amount'], label='Actual Data (Scikit-learn Test)', color='red', alpha=0.6, s=10)
plt.plot(sklearn_test_results['Date'], sklearn_test_results['y_pred'], label='Scikit-learn Predictions', color='green', linestyle='--')

plt.xlabel("Date")
plt.ylabel("Total Amount")
plt.title("Retail Sales Forecast and Predictions")
plt.legend()
plt.grid(True)
st.pyplot(fig)
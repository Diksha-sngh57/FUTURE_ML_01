Retail Sales Forecasting App
This project is a Streamlit web application for forecasting retail sales using a dataset from Kaggle. It employs two models: Prophet for time-series forecasting and Scikit-learn Linear Regression for predictive modeling based on additional features. The app visualizes the actual sales data, model predictions, and evaluation metrics.
Features

Loads and processes the Retail Sales Dataset.
Uses Prophet to forecast sales based on time-series data (Date and Total Amount).
Uses Scikit-learn Linear Regression to predict sales based on features like Age, Quantity, Price per Unit, and a numeric representation of Date.
Evaluates both models using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).
Visualizes actual data, Prophet forecasts with uncertainty intervals, and Linear Regression predictions in an interactive plot.

Prerequisites
To run this project, ensure you have the following installed:

Python 3.8 or higher
Required Python libraries:pip install streamlit pandas numpy matplotlib seaborn prophet scikit-learn



Installation

Clone the Repository:
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name


Download the Dataset:

Visit the Kaggle Retail Sales Dataset.
Download the retail_sales_dataset.csv file.
Place the CSV file in the root directory of the project (same directory as app.py).


Install Dependencies:Run the following command to install the required Python libraries:
pip install -r requirements.txt

Alternatively, install the libraries manually as listed in the prerequisites.


Usage

Run the Streamlit App:In the project directory, run:
streamlit run app.py

This will start the Streamlit server, and a browser window will open at http://localhost:8501. If it doesn't, copy the URL from the terminal and paste it into your browser.

Interact with the App:

View the data preview and information.
Check the Prophet and Scikit-learn model evaluations (MAE and RMSE).
Explore the interactive plot showing actual sales, Prophet forecasts, and Linear Regression predictions.


Stop the App:Press Ctrl+C in the terminal to stop the Streamlit server.


File Structure

app.py: Main Streamlit application script.
retail_sales_dataset.csv: The dataset file (must be downloaded from Kaggle and placed in the project directory).
README.md: This file, containing project documentation.
requirements.txt: List of required Python libraries.

Dataset
The dataset (retail_sales_dataset.csv) contains retail sales data with the following columns:

Date: Date of the transaction.
Age: Age of the customer.
Quantity: Number of items purchased.
Price per Unit: Price per item.
Total Amount: Total sales amount for the transaction (target variable).

Models

Prophet:

A time-series forecasting model that uses Date (ds) and Total Amount (y) to predict future sales.
Generates a 365-day forecast with uncertainty intervals.


Scikit-learn Linear Regression:

Uses features: Age, Quantity, Price per Unit, and Date_numeric (days since the earliest date).
Splits data into 80% training and 20% testing sets for evaluation.



Evaluation Metrics

Mean Absolute Error (MAE): Measures the average absolute difference between predictions and actual values.
Root Mean Squared Error (RMSE): Measures the square root of the average squared differences between predictions and actual values.

Visualization
The app includes a plot that displays:

Actual sales data from the dataset.
Prophet model forecasts with uncertainty intervals.
Scikit-learn Linear Regression predictions for the test set, plotted as a dashed line.
Actual test set data points for comparison.

Notes

Ensure the retail_sales_dataset.csv file is in the project directory before running the app.
The dataset must be downloaded manually from Kaggle due to API restrictions in the original script.
The app is designed to run locally using Streamlit. Ensure all dependencies are installed correctly to avoid errors.

License
This project is licensed under the MIT License. See the LICENSE file for details.
Acknowledgments

Dataset provided by Mohammad Talib.
Built using Streamlit, Prophet, and Scikit-learn.

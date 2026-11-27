
# Import required libraries
import pandas as pd
import numpy as np

# Import Multiple Linear Regression
from sklearn.linear_model import LinearRegression

# Import train-test splitting
from sklearn.model_selection import train_test_split

# Import evaluation metrics
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load the cleaned dataset
df = pd.read_csv('GradPath_Cleaned.csv')

# Select the four independent variables
X = df[['gre_score', 'toefl_score', 'cgpa', 'research']]

# Select the dependent variable
y = df['chance_of_admit']

# Divide the dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create the Multiple Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Generate predictions
y_pred = model.predict(X_test)

# Evaluate model performance
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

# Display regression coefficients
print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)

# Import joblib for model serialization
import joblib

# Save the trained regression model
joblib.dump(model, 'gradpath_model.pkl')

print("GradPath model saved successfully!")

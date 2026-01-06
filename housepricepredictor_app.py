import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

# Load the saved model and column names
model = joblib.load("house_price_model.pkl")
model_columns = joblib.load("model_columns.pkl")

# Web page setup
st.set_page_config(page_title="House Price Predictor", layout="wide")
st.title("🏠 House Price Prediction Web App")
st.markdown("""
Welcome to the **House Price Predictor App**! This application uses a trained machine learning model
(Random Forest Regressor) to estimate house prices based on user inputs. Simply fill in the details below,
and you'll receive an estimated price based on patterns learned from historical data.
""")

# Sidebar - Input form
st.sidebar.header("Enter House Features")
location = st.sidebar.selectbox("Location", ["Urban", "Suburban", "Rural"])
area = st.sidebar.slider("Area (in sq ft)", 500, 10000, 1500, step=100)
bedrooms = st.sidebar.selectbox("Bedrooms", [1, 2, 3, 4, 5])
condition = st.sidebar.selectbox("Condition", ["Excellent", "Good", "Fair", "Poor"])
garage = st.sidebar.selectbox("Garage", ["Yes", "No"])

# Collect inputs into a DataFrame
input_data = pd.DataFrame({
    'Location': [location],
    'Area': [area],
    'Bedrooms': [bedrooms],
    'Condition': [condition],
    'Garage': [garage]
})

# Encode categorical variables
input_encoded = pd.get_dummies(input_data)
input_encoded = input_encoded.reindex(columns=model_columns, fill_value=0)

# Main content - Display inputs
st.subheader("Your Input Summary")
st.table(input_data)

# Predict button
if st.button("🔍 Predict House Price"):
    prediction = model.predict(input_encoded)[0]
    st.success(f"💰 **Estimated House Price:** ₹{prediction:,.0f}")

    # Fake data for explanation (replace with real data if available)
    y_test = np.random.normal(loc=500000, scale=100000, size=100)
    y_predict = y_test + np.random.normal(loc=0, scale=15000, size=100)

    # Evaluation metrics (dummy values for demo)
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    mae = mean_absolute_error(y_test, y_predict)
    mse = mean_squared_error(y_test, y_predict)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_predict)

    st.markdown("### 📊 Model Evaluation Metrics (Sample Data)")
    st.write(f"**Mean Absolute Error (MAE):** ₹{mae:,.2f}")
    st.write(f"**Root Mean Squared Error (RMSE):** ₹{rmse:,.2f}")
    st.write(f"**R² Score:** {r2:.4f}")

    # Visualization
    fig, ax = plt.subplots()
    ax.scatter(y_test, y_predict, alpha=0.6, color='blue', label='Predictions')
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', label='Perfect Fit')
    ax.set_xlabel("Actual Prices")
    ax.set_ylabel("Predicted Prices")
    ax.set_title("Actual vs Predicted Prices")
    ax.legend()
    st.pyplot(fig)

st.markdown("""
---
#### ℹ️ About This App
This app was developed using **Streamlit** and a **Random Forest Regressor** model trained on historical house price data. 
It demonstrates a practical application of machine learning for real estate price prediction.\n
Project by Muhammad Ahmed Javed
""")

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

# Page configuration
st.set_page_config(page_title="Linear Regression App", layout="centered")

# load css
def load_css(file_name):
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
load_css("style.css")

#Title
st.markdown(""" 
<div class="card">
            <h1>Linear Regression </h1>
            <p> Predict <b> Tip Amount </b> from <b> Total Bill </b> using linear regression</p>

</div>
""", unsafe_allow_html=True)
# Load dataset
@st.cache_data
def load_data():
    df = sns.load_dataset('tips')
    return df
df = load_data()

# Dataset Preview
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Dataset Preview")
st.dataframe(df.head())
st.markdown('</div>', unsafe_allow_html=True)

# Prepare data
x = df[['total_bill']]  # Feature o/p 2d
y=df['tip']          # Target o/p 1d
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# Model training
model = LinearRegression()
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

# Metrics
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mae=mean_absolute_error(y_test,y_pred)
rmse=np.sqrt(mse)
adj_r2=1-(1-r2)*(len(y_test)-1)/(len(y_test)-2)

# Visualization
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Linear Regression Results")
fig, ax = plt.subplots()
ax.scatter(df['total_bill'], df['tip'], color='blue')
ax.plot(df['total_bill'], model.predict(scaler.transform(x)), color='red',)
ax.set_xlabel('Total Bill')
ax.set_ylabel('Tip Amount')
ax.set_title('Actual vs Predicted Tip Amount')
st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)

# Performance Metrics
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Model Performance Metrics")
c1,c2,c3,c4=st.columns(4)
c1.metric("MAE (Mean Absolute Error)",f"{mae:.2f}")
c2.metric("RMSE (Root Mean Square Error)",f"{rmse:.2f}")
c3.metric("R² (R Squared)",f"{r2:.2f}")
c4.metric("Adjusted R²",f"{adj_r2:.2f}")
st.markdown('</div>', unsafe_allow_html=True)

# m & c
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Model Coefficients")
st.write(f"Coefficient (m): {model.coef_[0]:.4f}")
st.write(f"Intercept (c): {model.intercept_:.4f}")
st.markdown('</div>', unsafe_allow_html=True)

# Predictive System
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Predictive System")  
user_input = st.slider("Enter Total Bill Amount:", min_value=float(df['total_bill'].min()), max_value=float(df['total_bill'].max()), value=30.0)
st.markdown(f"<p class='prediction-box'>Predicted Tip Amount: <b>${model.predict(scaler.transform([[user_input]]))[0]:.2f}</b></p>", unsafe_allow_html=True)
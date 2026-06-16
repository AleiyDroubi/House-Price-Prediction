import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.inspection import permutation_importance

# Import your modules
import sys
sys.path.append('../src')
from feature_engineering import engineer_features
from predict import load_model, predict

# Page configuration
st.set_page_config(
    page_title="🏠 House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
        .main-header {
            font-size: 2.5rem;
            font-weight: 700;
            color: #1E88E5;
            text-align: center;
            margin-bottom: 1rem;
        }
        .prediction-box {
            background-color: #f0f2f6;
            padding: 2rem;
            border-radius: 1rem;
            text-align: center;
            margin: 1rem 0;
        }
        .prediction-value {
            font-size: 3rem;
            font-weight: 700;
            color: #1E88E5;
        }
        .feature-card {
            background-color: white;
            padding: 1rem;
            border-radius: 0.5rem;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            margin: 0.5rem 0;
        }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="main-header">🏠 California House Price Predictor</div>', unsafe_allow_html=True)
st.markdown("### Predict median house prices using machine learning")

# Sidebar - About
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3170/3170808.png", width=100)
    st.markdown("## About")
    st.markdown("""
    This app uses a **LightGBM** model to predict median house prices 
    in California based on housing and location features.
    
    **Model Performance:**
    - R² Score: **0.847**
    - RMSE: **$44,818**
    - MAE: **$29,631**
    
    **Features used:**
    - Location (longitude, latitude)
    - Housing median age
    - Total rooms / bedrooms
    - Population / households
    - Median income
    - Ocean proximity
    """)
    
    st.markdown("---")
    st.caption("Made with ❤️ using Streamlit")

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 📍 Location & House Details")
    
    # Create two columns for inputs
    col_a, col_b = st.columns(2)
    
    with col_a:
        longitude = st.number_input(
            "Longitude",
            min_value=-124.5,
            max_value=-114.0,
            value=-122.23,
            format="%.4f",
            help="Geographic coordinate (negative = west)"
        )
        
        latitude = st.number_input(
            "Latitude",
            min_value=32.5,
            max_value=42.0,
            value=37.88,
            format="%.4f",
            help="Geographic coordinate"
        )
        
        housing_median_age = st.slider(
            "Housing Median Age (years)",
            min_value=1,
            max_value=60,
            value=41,
            help="Median age of houses in the block"
        )
        
        total_rooms = st.number_input(
            "Total Rooms",
            min_value=1,
            max_value=20000,
            value=880,
            step=10,
            help="Total number of rooms in the block"
        )
    
    with col_b:
        total_bedrooms = st.number_input(
            "Total Bedrooms",
            min_value=1,
            max_value=5000,
            value=129,
            step=5,
            help="Total number of bedrooms in the block"
        )
        
        population = st.number_input(
            "Population",
            min_value=1,
            max_value=50000,
            value=322,
            step=10,
            help="Population in the block"
        )
        
        households = st.number_input(
            "Households",
            min_value=1,
            max_value=10000,
            value=126,
            step=5,
            help="Number of households in the block"
        )
        
        median_income = st.number_input(
            "Median Income ($10,000s)",
            min_value=0.5,
            max_value=15.0,
            value=8.33,
            step=0.1,
            format="%.2f",
            help="Median income in tens of thousands"
        )

with col2:
    st.markdown("### 🌊 Ocean Proximity")
    
    ocean_proximity = st.selectbox(
        "Distance to Ocean",
        options=['NEAR BAY', 'NEAR OCEAN', 'INLAND', 'ISLAND'],
        index=0,
        help="Proximity to the ocean"
    )
    
    st.markdown("---")
    
    # Display feature summary
    st.markdown("### 📊 Feature Summary")
    feature_data = {
        "Longitude": longitude,
        "Latitude": latitude,
        "Housing Age": housing_median_age,
        "Total Rooms": total_rooms,
        "Total Bedrooms": total_bedrooms,
        "Population": population,
        "Households": households,
        "Median Income": median_income,
        "Ocean": ocean_proximity
    }
    
    for key, value in feature_data.items():
        st.markdown(f"**{key}:** {value}")

# Predict button
st.markdown("---")
col_center = st.columns([1, 2, 1])[1]

with col_center:
    predict_button = st.button("🔮 Predict House Price", use_container_width=True, type="primary")

# Prediction logic
if predict_button:
    with st.spinner("Calculating prediction..."):
        # Prepare input data
        input_data = pd.DataFrame({
            'longitude': [longitude],
            'latitude': [latitude],
            'housing_median_age': [housing_median_age],
            'total_rooms': [total_rooms],
            'total_bedrooms': [total_bedrooms],
            'population': [population],
            'households': [households],
            'median_income': [median_income],
            'ocean_proximity': [ocean_proximity]
        })
        
        try:
            # Load model
            model = load_model('../models/final_model.pkl')
            
            # Predict
            prediction = predict(model, input_data)[0]
            
            # Display result
            st.markdown("---")
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown(f"""
                <div class="prediction-box">
                    <h3 style='color: #333; font-size: 1.2rem;'>
                        🏠 Predicted House Price
                    </h3>
                    <div class="prediction-value">${prediction :,.2f}</div>
                    <p style="color: #666; font-size: 0.9rem;">
                        Based on California housing market data
                    </p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown("### 📈 Confidence & Explanation")
                
                # Confidence based on model performance
                confidence = min(0.847 * 100, 95)
                
                # Price category
                if prediction < 150000:
                    category = "🏚️ Affordable"
                    color = "green"
                elif prediction < 250000:
                    category = "🏠 Moderate"
                    color = "blue"
                elif prediction < 400000:
                    category = "🏡 Premium"
                    color = "orange"
                else:
                    category = "🏰 Luxury"
                    color = "red"
                
                st.metric("Model Confidence", f"{confidence:.1f}%")
                st.metric("Price Category", category)
                
                # Simple explanation
                st.info(f"""
                💡 **Key drivers:**  
                - Median income of {median_income}: {'High' if median_income > 6 else 'Moderate'}  
                - Ocean proximity: {ocean_proximity}  
                - Housing age: {housing_median_age} years
                """)
                
        except Exception as e:
            st.error(f"❌ Error making prediction: {str(e)}")
            st.info("Please ensure the model is trained and saved at `models/final_model.pkl`")
else:
    # Show example prediction info
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #888; padding: 1rem;">
        <p>Adjust the parameters and click <strong>"Predict House Price"</strong> to get a prediction</p>
        <p style="font-size: 0.8rem;">
            💡 <strong>Tip:</strong> Increase median income or choose ocean proximity to see higher price predictions
        </p>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.caption("California Housing Dataset | LightGBM Model | Streamlit App")
import pandas as pd
import joblib
from feature_engineering import engineer_features


def load_model(model_path='models/final_model.pkl'):
    """
    Load the saved model.
    
    Parameters:
    model_path (str): Path to the saved model file.
    
    Returns:
    model: Loaded model object.
    """
    try:
        model = joblib.load(model_path)
        print(f"✅ Model loaded from {model_path}")
        return model
    except FileNotFoundError:
        print(f"❌ Error: Model not found at {model_path}")
        return None


def predict(model, new_data):
    """
    Make predictions on new data.
    
    Parameters:
    model: Trained model object.
    new_data: pandas DataFrame with required features.
    
    Returns:
    predictions: numpy array of predictions.
    """
    # Check if model is loaded
    if model is None:
        raise ValueError("Model is None. Load the model first.")
    
    # Feature engineering
    new_data_fe = engineer_features(new_data)
    
    # Predict
    predictions = model.predict(new_data_fe)
    
    return predictions


def predict_from_file(new_data_path, model_path='models/final_model.pkl'):
    """
    Load model, load data from file, and make predictions.
    
    Parameters:
    new_data_path (str): Path to CSV file with new data.
    model_path (str): Path to saved model.
    
    Returns:
    predictions: numpy array of predictions.
    """
    # Load model
    model = load_model(model_path)
    
    # Load new data
    new_data = pd.read_csv(new_data_path)
    print(f"✅ Loaded {len(new_data)} samples from {new_data_path}")
    
    # Predict
    return predict(model, new_data)


# ============================================================
# Testing block (only runs when script is executed directly)
# ============================================================
if __name__ == "__main__":
    # Load model
    model = load_model()
    
    if model is not None:
        # Sample new data
        sample = pd.DataFrame({
            'longitude': [-122.23],
            'latitude': [37.88],
            'housing_median_age': [41],
            'total_rooms': [880],
            'total_bedrooms': [129],
            'population': [322],
            'households': [126],
            'median_income': [8.3252],
            'ocean_proximity': ['NEAR BAY']
        })
        
        # Predict
        pred = predict(model, sample)
        print(f"\n🔮 Predicted house price: ${pred[0] * 100000:.2f}")
        
        
        print(f"Raw prediction: {pred[0]}")
    else:
        print("❌ Cannot make predictions without a model.")
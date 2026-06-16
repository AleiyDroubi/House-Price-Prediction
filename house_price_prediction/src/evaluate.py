import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from feature_engineering import engineer_features


def evaluate_model(model, X_test, y_test, verbose=True):
    """
    Evaluate the model and print metrics.
    
    Parameters:
    model: Trained model object.
    X_test: pandas DataFrame with test features.
    y_test: pandas Series or numpy array with test targets.
    verbose: bool, whether to print results.
    
    Returns:
    dict: Dictionary with RMSE, MAE, R².
    """
    # Feature engineering
    X_test_fe = engineer_features(X_test)
    
    # Predict
    y_pred = model.predict(X_test_fe)
    
    # Metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    if verbose:
        print("=" * 50)
        print("MODEL PERFORMANCE")
        print("=" * 50)
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE:  {mae:.4f}")
        print(f"R²:   {r2:.4f}")
        print("=" * 50)
    
    return {'RMSE': rmse, 'MAE': mae, 'R2': r2}


def evaluate_from_files(X_test_path, y_test_path=None, model_path='models/final_model.pkl', target_col='median_house_value'):
    """
    Load model and data from files, then evaluate.
    
    Parameters:
    X_test_path (str): Path to CSV with test features.
    y_test_path (str, optional): Path to CSV with test targets. If None, assumes target is in X_test file.
    model_path (str): Path to saved model.
    target_col (str): Name of target column if y is in X_test file.
    
    Returns:
    dict: Dictionary with RMSE, MAE, R².
    """
    # Load model
    model = joblib.load(model_path)
    print(f"✅ Model loaded from {model_path}")
    
    # Load test features
    X_test = pd.read_csv(X_test_path)
    print(f"✅ Loaded {len(X_test)} samples from {X_test_path}")
    
    # Load target
    if y_test_path is not None:
        y_test = pd.read_csv(y_test_path).values.ravel()
        print(f"✅ Loaded target from {y_test_path}")
    else:
        # Assuming target is in the same file
        if target_col not in X_test.columns:
            raise ValueError(f"Target column '{target_col}' not found in {X_test_path}")
        y_test = X_test[target_col].values
        X_test = X_test.drop(columns=[target_col])
        print(f"✅ Target column '{target_col}' extracted from test data")
    
    return evaluate_model(model, X_test, y_test)


# ============================================================
# Testing block (only runs when script is executed directly)
# ============================================================
if __name__ == "__main__":
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split
    import numpy as np
    
    print("Loading California Housing data...")
    data = fetch_california_housing()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target
    
    # Add ocean_proximity (simulated)
    np.random.seed(42)
    X['ocean_proximity'] = pd.cut(
        np.random.rand(len(X)), 
        bins=4, 
        labels=['NEAR BAY', 'INLAND', 'NEAR OCEAN', 'ISLAND']
    )
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Load model
    try:
        model = joblib.load('models/final_model.pkl')
        print("✅ Model loaded successfully")
        
        # Evaluate
        results = evaluate_model(model, X_test, y_test)
        
        # Also demonstrate evaluate_from_files
        # Save test data to CSV first
        X_test.to_csv('data/processed/X_test.csv', index=False)
        pd.DataFrame(y_test, columns=['median_house_value']).to_csv('data/processed/y_test.csv', index=False)
        
        print("\n" + "=" * 50)
        print("Testing evaluate_from_files...")
        print("=" * 50)
        results2 = evaluate_from_files(
            X_test_path='data/processed/X_test.csv',
            y_test_path='data/processed/y_test.csv',
            model_path='models/final_model.pkl'
        )
        
    except FileNotFoundError:
        print("❌ Model not found. Train the model first using train.py")
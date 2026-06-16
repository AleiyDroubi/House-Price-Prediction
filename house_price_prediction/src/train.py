import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from feature_engineering import engineer_features


def get_preprocessor_with_features(numerical_cols, categorical_cols):
    """
    Create a preprocessor with the given column lists.
    """
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])
    
    return preprocessor


def train_model(X_train, y_train):
    """
    Train the final model with pipeline.
    """
    # Feature engineering
    X_train_fe = engineer_features(X_train)
    
    # Define columns after feature engineering
    numerical_cols_fe = [
        'longitude', 'latitude', 'housing_median_age', 'total_rooms',
        'total_bedrooms', 'population', 'households', 'median_income',
        'rooms_per_household', 'bedrooms_per_household',
        'population_per_household', 'bedrooms_per_room',
        'income_x_rooms', 'income_x_age'
    ]
    
    categorical_cols_fe = ['ocean_proximity']
    
    # Get preprocessor with updated columns
    preprocessor = get_preprocessor_with_features(numerical_cols_fe, categorical_cols_fe)
    
    # Build pipeline
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', LGBMRegressor(
            n_estimators=100,
            max_depth=20,
            num_leaves=63,
            learning_rate=0.1,
            subsample=1.0,
            random_state=42,
            verbose=-1
        ))
    ])
    
    # Train
    pipeline.fit(X_train_fe, y_train)
    
    # Save model
    joblib.dump(pipeline, 'models/final_model.pkl')
    print("✅ Model saved to models/final_model.pkl")
    
    return pipeline
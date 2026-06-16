import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# ============================================================
# SECTION 1: DATA CLEANING FUNCTIONS
# ============================================================

def handle_missing_values(df):
    """
    Handle missing values in the dataset.
    If no missing values exist, function confirms and returns unchanged df.
    """
    # Check missing values
    missing_pct = df.isnull().sum() / len(df) * 100
    missing_cols = missing_pct[missing_pct > 0]
    
    if len(missing_cols) == 0:
        print("✅ No missing values found.")
        return df
    
    # Numerical columns: median imputation (more robust than mean)
    numerical_cols = df.select_dtypes(include='number').columns
    for col in numerical_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
            print(f"  Imputed {col} with median: {df[col].median()}")
    
    # Categorical columns: 'None' category or mode
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            # If missing means "feature absent" (e.g., Alley, PoolQC)
            df[col] = df[col].fillna('None')
            print(f"  Imputed {col} with 'None'")
    
    return df


def detect_outliers(df, column):
    """
    Detect outliers using IQR method.
    Returns outlier counts and decisions.
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    
    outliers = df[(df[column] < lower) | (df[column] > upper)]
    outlier_count = len(outliers)
    outlier_pct = outlier_count / len(df) * 100
    
    print(f"\n{column} outlier detection:")
    print(f"  Lower bound: {lower:.2f}")
    print(f"  Upper bound: {upper:.2f}")
    print(f"  Outliers: {outlier_count} ({outlier_pct:.2f}%)")
    
    if outlier_count == 0:
        print(f"  ✅ No outliers found in {column}.")
    else:
        print(f"  ⚠️ Outliers exist. For house prices, genuine luxury homes are typically kept.")
    
    return outliers, lower, upper


def clean_data(df, target='median_house_value'):
    """
    Main cleaning function.
    """
    print("=" * 50)
    print("DATA CLEANING")
    print("=" * 50)
    
    # 1. Handle missing values
    print("\n1. Handling missing values...")
    df = handle_missing_values(df)
    
    # 2. Detect outliers in target variable
    print("\n2. Detecting outliers...")
    outliers, lower, upper = detect_outliers(df, target)
    
    # 3. Decision: Keep outliers (for house prices, genuine luxury homes are typically kept)
    # If you choose to cap instead:
    # df[target] = df[target].clip(lower, upper)
    
    print("\n✅ Data cleaning complete.")
    print(f"   Shape after cleaning: {df.shape}")
    
    return df


# ============================================================
# SECTION 2: PREPROCESSOR FOR PIPELINE
# ============================================================

def get_preprocessor():
    """
    Create and return a ColumnTransformer for preprocessing.
    """
    numerical_cols = [
        'longitude', 'latitude', 'housing_median_age', 'total_rooms',
        'total_bedrooms', 'population', 'households', 'median_income'
    ]
    
    categorical_cols = ['ocean_proximity']
    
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
import pandas as pd
import numpy as np


def engineer_features(df):
    """
    Create features for California Housing dataset.
    """
    df = df.copy()
    
    # 1. Ratios and per-capita features (with safety to avoid division by zero)
    df['rooms_per_household'] = df['total_rooms'] / (df['households'] + 1e-6)
    df['bedrooms_per_household'] = df['total_bedrooms'] / (df['households'] + 1e-6)
    df['population_per_household'] = df['population'] / (df['households'] + 1e-6)
    df['bedrooms_per_room'] = df['total_bedrooms'] / (df['total_rooms'] + 1e-6)
    
    # 2. Interaction features
    df['income_x_rooms'] = df['median_income'] * df['rooms_per_household']
    df['income_x_age'] = df['median_income'] * df['housing_median_age']
    
    # 3. Handle infinity values (if any)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna(0)
    
    # 4. Drop original columns (optional - uncomment if needed)
    # df = df.drop(['total_rooms', 'total_bedrooms', 'population', 'households',
    #               'longitude', 'latitude', 'housing_median_age'], axis=1)
    
    return df
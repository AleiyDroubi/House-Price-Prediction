import pandas as pd
import joblib
from src.preprocessing import clean_data  # Only import what you need
from src.feature_engineering import engineer_features
from lightgbm import LGBMRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score

# 1. Load raw data
df = pd.read_csv('/home/droubi205/Documents/house_price_prediction/data/raw/housing.csv')

# 2. Clean data
df_clean = clean_data(df)

# 3. Engineer features
df_fe = engineer_features(df_clean)

# 4. Define features and target
X = df_fe.drop('median_house_value', axis=1)
y = df_fe['median_house_value']

# 5. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Define columns after feature engineering
numerical_cols_fe = [
    'longitude', 'latitude', 'housing_median_age', 'total_rooms',
    'total_bedrooms', 'population', 'households', 'median_income',
    'rooms_per_household', 'bedrooms_per_household',
    'population_per_household', 'bedrooms_per_room',
    'income_x_rooms', 'income_x_age'
]
categorical_cols_fe = ['ocean_proximity']

# 7. Build preprocessor
numerical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first'))
])

preprocessor = ColumnTransformer([
    ('num', numerical_transformer, numerical_cols_fe),
    ('cat', categorical_transformer, categorical_cols_fe)
])

# 8. Build pipeline with LightGBM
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

# 9. Train
pipeline.fit(X_train, y_train)

# 10. Save model
joblib.dump(pipeline, 'models/final_model.pkl')
print("✅ Model saved to models/final_model.pkl")

# 11. Quick evaluation
y_pred = pipeline.predict(X_test)
print(f"Test R²: {r2_score(y_test, y_pred):.4f}")
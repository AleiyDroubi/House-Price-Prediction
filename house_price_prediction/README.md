# 🏠 California House Price Predictor

A machine learning project that predicts median house prices in California using the California Housing dataset. Built with Python, Scikit-learn, LightGBM, and deployed as a Streamlit web application.

---

## 📊 Project Overview

| Aspect | Description |
|--------|-------------|
| **Problem** | Predict median house prices based on housing and location features |
| **Dataset** | California Housing (20,640 samples, 8 features) |
| **Target** | `median_house_value` (in USD) |
| **Best Model** | LightGBM — **R²: 0.847** |
| **Deployment** | Streamlit web application |

---

## 📁 Repository Structure
House-Price-Prediction/
│
├── data/
│ ├── raw/ # Raw California Housing data
│ └── processed/ # Cleaned and engineered data
│
├── notebooks/ # Jupyter notebooks (EDA, modeling, tuning)
|── lgbm.py #made the light gbm model
├── src/
│ ├── preprocessing.py # Data cleaning and preprocessing functions
│ ├── feature_engineering.py # Feature creation functions
│ ├── train.py # Model training pipeline
│ ├── predict.py # Prediction functions
│ └── evaluate.py # Model evaluation metrics
│
├── models/
│ └── final_model.pkl # Trained LightGBM model
│
├── app/
│ └── app.py # Streamlit web application
│
├── requirements.txt # Python dependencies
├── README.md # Project documentation



---

## 🔍 Exploratory Data Analysis (EDA)

- Target distribution analysis (skewness: -0.17 → nearly normal)
- Correlation heatmap to identify feature relationships
- Scatterplots to visualize feature-target relationships
- Missing value analysis and outlier detection

---

## 🛠️ Feature Engineering

Created new features to improve model performance:

| Feature | Description |
|---------|-------------|
| `rooms_per_household` | Total rooms ÷ households |
| `bedrooms_per_household` | Total bedrooms ÷ households |
| `population_per_household` | Population ÷ households |
| `bedrooms_per_room` | Bedrooms ÷ rooms |
| `income_x_rooms` | Median income × rooms per household |
| `income_x_age` | Median income × housing median age |

---

## 🤖 Model Performance

| Model | R² | RMSE | MAE |
|-------|-----|------|-----|
| LightGBM (Tuned) | **0.847** | 44,818 | 29,631 |
| XGBoost | 0.831 | 47,086 | 31,302 |
| Random Forest | 0.811 | 49,829 | 32,784 |
| Gradient Boosting | 0.780 | 53,765 | 37,095 |
| Linear Regression | 0.632 | 69,507 | 49,772 |

---

## ⚙️ Hyperparameter Tuning

Best LightGBM parameters:

| Parameter | Value |
|-----------|-------|
| `n_estimators` | 100 |
| `max_depth` | 20 |
| `num_leaves` | 63 |
| `learning_rate` | 0.1 |
| `subsample` | 1.0 |

---

## 📈 Model Explainability (SHAP)

- **Feature importance:** Median income is the most important predictor
- **Direction:** Higher income → Higher house price
- **Ocean proximity:** Houses near the ocean have higher prices
- **Bedrooms per room:** More bedrooms per room → Lower price (smaller houses)

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Git

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/House-Price-Prediction.git
cd House-Price-Prediction

# Install dependencies
pip install -r requirements.txt

# Run Streamlit app
cd app
streamlit run app.py

📝 License

MIT License
👤 Author

Aleiy Droubi
https://github.com/AleiyDroubi

https://www.linkedin.com/in/aleiydroubi/

⭐ Acknowledgments

    California Housing dataset from Scikit-learn

    LightGBM for efficient gradient boosting

    Streamlit for easy app deployment

text


---

### One Sentence Summary

**The README includes project overview, repository structure, EDA, feature engineering, model performance, hyperparameters, SHAP explainability, quick start, and deployment instructions.**
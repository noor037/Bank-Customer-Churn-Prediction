🏦 Bank Customer Churn Prediction

Predicting whether a bank customer is likely to churn using machine learning and deploying the model via a Streamlit web app.

## Project Overview

Customer churn is a critical issue for banks, impacting revenue and growth. This project uses a supervised machine learning pipeline to predict churn based on customer demographics and account activity. The final model is deployed as an interactive web app for real-time predictions.

##  Dataset

- **Source**: `Bank Customer Churn Prediction.csv`
- **Features**:
  - `customer_id`, `gender`, `age`, `tenure`, `balance`, `products_number`, `credit_card`, `active_member`, `estimated_salary`, `country`
  - **Target**: `churn` (0 = stays, 1 = churns)

##  Workflow Summary

### 1. Data Preprocessing
- Removed duplicates and handled missing values
- Encoded categorical features (`gender`, `country`, etc.)
- Applied one-hot encoding for `country`
- Balanced the dataset using **SMOTE** to address class imbalance

### 2. Feature Scaling
- Standardized features using `StandardScaler` for optimal model performance

### 3. Model Training
- Used **Gaussian Naive Bayes** for classification
- Split data into training and testing sets (70/30)
- Evaluated using `accuracy_score`

### 4. Model Deployment
- Saved trained model and scaler using `pickle`
- Built a **Streamlit** app for user-friendly prediction interface

##  Streamlit Web App

The app allows users to input customer details and get a churn prediction instantly.

###  Features
- Interactive sliders and dropdowns for input
- Real-time prediction using the trained model
- Clear feedback: ✅ Likely to stay or ❌ Likely to churn

###  Run Locally

```bash
# Clone the repo
git clone https://github.com/noor037/Bank-Customer-Churn-Prediction.git
cd Bank-Customer-Churn-Prediction
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run C:\Users\acer\Desktop\Datasets.ml\scaler.py
```

## 📁 File Structure

```bash
├── Bank Customer Churn Prediction.csv
├── NB_model.pkl              # Trained Naive Bayes model
├── scaler.pkl                # StandardScaler object
├── scaler.py                 # Streamlit web app
├── main.ipynb                # Jupyter notebook with full pipeline
├── README.md                 # Project documentation
```

##  Tech Stack

| Tool/Library        | Purpose                          |
|---------------------|----------------------------------|
| Pandas              | Data manipulation                |
| Scikit-learn        | ML modeling and preprocessing    |
| imbalanced-learn    | SMOTE for class balancing        |
| Streamlit           | Web app deployment               |
| Pickle              | Model serialization              |
| Seaborn             | Data visualization               |

##  Model Performance

- **Model**: Gaussian Naive Bayes
- **Accuracy**: *Reported via `accuracy_score` on test set*




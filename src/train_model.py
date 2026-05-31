import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report
import joblib
import os


# 1. Load Data
def train_pipeline():
    # Update this path to your actual CSV location
    df = pd.read_csv("../data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")

    # 2. Data Cleaning
    df.drop("customerID", axis=1, inplace=True)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.dropna(inplace=True)

    # 3. Feature Engineering
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    
    # Convert categorical to dummies
    df = pd.get_dummies(df, drop_first=True)

    # 4. Split Data
    X = df.drop("Churn", axis=1)
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Train Model
    model = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5)
    model.fit(X_train, y_train)

    # 6. Evaluation
    preds = model.predict(X_test)
    print("Model Performance:\n", classification_report(y_test, preds))

    # 7. Save Model AND Column names
    joblib.dump(model, "../models/churn_model.pkl")
    joblib.dump(X.columns.tolist(), "../models/model_columns.pkl")
    print("Model and Columns saved to /models/")

if __name__ == "__main__":
    train_pipeline()
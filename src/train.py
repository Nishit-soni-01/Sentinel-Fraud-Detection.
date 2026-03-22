import os
import joblib
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

def run_training_pipeline():
    # 1. Generate/Load Data
    print("🚀 Initializing Sentinel-AI Data Pipeline...")
    X, y = make_classification(n_samples=10000, n_features=20, weights=[0.98], random_state=42)
    
    # 2. Stratified Split (Ensures fraud is in both sets)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

    # 3. Define Hyperparameter Search Space
    param_grid = {
        'C': [0.01, 0.1, 1, 10],
        'penalty': ['l2'],
        'solver': ['liblinear', 'saga'],
        'class_weight': [{0: 1, 1: 50}, {0: 1, 1: 100}]
    }

    # 4. Randomized Search
    print("🔍 Optimizing Hyperparameters for Fraud Recall...")
    model = LogisticRegression(max_iter=1000)
    search = RandomizedSearchCV(model, param_grid, n_iter=10, scoring='f1', cv=5, n_jobs=-1)
    search.fit(X_train, y_train)

    # 5. Evaluate the Best Model
    best_model = search.best_estimator_
    y_probs = best_model.predict_proba(X_test)[:, 1]
    
    print("\n✅ Training Complete. Model Performance:")
    print(f"AUC-ROC Score: {roc_auc_score(y_test, y_probs):.4f}")
    
    # 6. Save the Model to the 'models' folder
    # This creates the path safely regardless of OS (Windows/Linux)
    model_path = os.path.join('models', 'fraud_model.pkl')
    joblib.dump(best_model, model_path)
    print(f"💾 Model serialized and saved to: {model_path}")

if __name__ == "__main__":
    run_training_pipeline()
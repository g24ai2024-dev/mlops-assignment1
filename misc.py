# misc.py
"""
Utility functions for loading the Boston dataset, splitting, preprocessing,
training, evaluating, and saving models.
This file is reused by both train.py and train2.py.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib

def load_data():
    """
    Load the Boston Housing dataset from CMU’s stat library.
    Returns: pandas DataFrame with features + MEDV (target).
    """
    url = "http://lib.stat.cmu.edu/datasets/boston"
    raw_df = pd.read_csv(url, sep="\s+", skiprows=22, header=None)
    
    # features are spread over two rows in the source file
    data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
    target = raw_df.values[1::2, 2]
    
    feature_names = [
        "CRIM","ZN","INDUS","CHAS","NOX","RM","AGE",
        "DIS","RAD","TAX","PTRATIO","B","LSTAT"
    ]
    
    df = pd.DataFrame(data, columns=feature_names)
    df["MEDV"] = target
    return df

def get_X_y(df, target_col="MEDV"):
    """Split dataframe into features and target."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y

def split_data(X, y, test_size=0.2, random_state=42):
    """Train-test split."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def preprocess(X_train, X_test, scaler=None):
    """Standardize features (fit on train, transform both)."""
    if scaler is None:
        scaler = StandardScaler()
        scaler.fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), scaler

def train_model(model, X_train, y_train):
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    return mean_squared_error(y_test, preds)

def save_model(model, path="model.pkl"):
    joblib.dump(model, path)

def load_model(path="model.pkl"):
    return joblib.load(path)

def run_repeated_experiment(model_factory, X, y, n_runs=5, test_size=0.2, base_random_state=42, scale=True):
    """
    Run multiple experiments with different random splits.
    Returns list of MSEs and their average.
    """
    mses = []
    for i in range(n_runs):
        rs = base_random_state + i
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size, random_state=rs)
        
        if scale:
            X_train_scaled, X_test_scaled, _ = preprocess(X_train, X_test)
        else:
            X_train_scaled, X_test_scaled = X_train, X_test
        
        model = model_factory() if callable(model_factory) else model_factory
        trained = train_model(model, X_train_scaled, y_train)
        mse = evaluate_model(trained, X_test_scaled, y_test)
        mses.append(mse)
    
    return mses, np.mean(mses)
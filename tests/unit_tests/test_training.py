# tests/unit_tests/test_training.py
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from my_package import training  # your training.py module

def test_linear_regression_fit_predict():
    # minimal synthetic dataset
    X = pd.DataFrame({"feature1": [1,2,3], "feature2": [4,5,6]})
    y = pd.Series([7,8,9])
    model = LinearRegression()
    model.fit(X, y)
    preds = model.predict(X)
    mse = mean_squared_error(y, preds)
    
    assert mse < 1e-10  # small numerical error

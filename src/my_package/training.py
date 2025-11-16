from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from scipy.stats import randint
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

def train_linear_model(X, y):
    model = LinearRegression()
    model.fit(X, y)
    predictions = model.predict(X)
    rmse = np.sqrt(mean_squared_error(y, predictions))
    mae = mean_absolute_error(y, predictions)
    return model, rmse, mae

def train_decision_tree(X, y):
    model = DecisionTreeRegressor(random_state=42)
    model.fit(X, y)
    predictions = model.predict(X)
    rmse = np.sqrt(mean_squared_error(y, predictions))
    return model, rmse

def train_random_forest(X, y, param_distribs=None, grid_params=None):
    rf = RandomForestRegressor(random_state=42)
    if param_distribs:
        search = RandomizedSearchCV(rf, param_distributions=param_distribs, n_iter=10, cv=5,
                                    scoring='neg_mean_squared_error', random_state=42)
    elif grid_params:
        search = GridSearchCV(rf, grid_params, cv=5, scoring='neg_mean_squared_error', return_train_score=True)
    else:
        rf.fit(X, y)
        return rf
    search.fit(X, y)
    return search.best_estimator_

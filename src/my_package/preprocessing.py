# src/my_package/preprocessing.py
import pandas as pd

def income_cat_proportions(data: pd.DataFrame) -> pd.Series:
    props = data["income_cat"].value_counts() / len(data)
    props.name = None  # remove the name to match test
    return props


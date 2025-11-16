import pandas as pd
from my_package import preprocessing

def test_income_cat_proportions():
    data = pd.DataFrame({"income_cat": [1, 2, 2, 3, 3, 3]})
    props = preprocessing.income_cat_proportions(data)
    expected = pd.Series({1: 1/6, 2: 2/6, 3: 3/6})
    pd.testing.assert_series_equal(
    props.sort_index(),
    expected.sort_index(),
    check_names=False)


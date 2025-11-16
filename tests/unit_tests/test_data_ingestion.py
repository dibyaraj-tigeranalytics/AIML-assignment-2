# tests/unit_tests/test_data_ingestion.py
import os
import pytest
from my_package import data_ingestion

def test_fetch_housing_data_creates_folder(tmp_path):
    test_path = tmp_path / "housing"
    data_ingestion.fetch_housing_data(housing_path=test_path)
    assert os.path.exists(test_path / "housing.tgz")

def test_load_housing_data_returns_dataframe(tmp_path):
    # Prepare a minimal CSV for testing
    test_path = tmp_path / "housing"
    os.makedirs(test_path, exist_ok=True)
    csv_file = test_path / "housing.csv"
    csv_file.write_text("longitude,latitude,median_income\n1,2,3\n4,5,6")
    
    df = data_ingestion.load_housing_data(housing_path=test_path)
    assert df.shape == (2, 3)
    assert "median_income" in df.columns

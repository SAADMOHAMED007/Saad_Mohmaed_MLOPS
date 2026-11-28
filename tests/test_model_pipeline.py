import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

# Ajouter la racine du projet au chemin Python
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from model_pipeline import (
    prepare_data, train_model, evaluate_model, save_model, load_model
)


# ---------- Données de test fabriquées à la main ----------
@pytest.fixture
def small_data():
    x = np.array([[1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7]])
    y = np.array([0, 0, 0, 1, 1, 1])
    return x, y


@pytest.fixture
def fake_csv(tmp_path):
    """Petit CSV au même format que Churn_Modelling.csv (10 lignes)."""
    df = pd.DataFrame({
        "RowNumber": range(1, 11),
        "CustomerId": range(100, 110),
        "Surname": ["A"] * 10,
        "CreditScore": [600, 650, 700, 550, 620, 680, 710, 590, 640, 670],
        "Geography": ["France"] * 10,
        "Gender": ["Male", "Female"] * 5,
        "Age": [30, 40, 50, 35, 45, 28, 55, 33, 41, 60],
        "Tenure": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "Balance": [0.0, 1000.0, 2000.0, 3000.0, 4000.0,
                    5000.0, 6000.0, 7000.0, 8000.0, 9000.0],
        "NumOfProducts": [1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
        "HasCrCard": [1, 0] * 5,
        "IsActiveMember": [1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
        "EstimatedSalary": [50000.0] * 10,
        "Exited": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    })
    path = tmp_path / "fake.csv"
    df.to_csv(path, index=False)
    return path, df


# ---------- prepare_data ----------
def test_prepare_data_normal(fake_csv, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # scaler.joblib sera créé ici, pas dans ton projet
    path, _ = fake_csv
    x_train, x_test, y_train, y_test = prepare_data(str(path))
    assert len(x_train) == 8 and len(x_test) == 2  # découpage 80/20
    assert len(x_train) == len(y_train)
    assert not np.isnan(x_train).any()


def test_prepare_data_removes_missing_values(fake_csv, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    path, df = fake_csv
    df.loc[0, "Age"] = np.nan          # cas limite : une valeur manquante
    df.to_csv(path, index=False)
    x_train, x_test, _, _ = prepare_data(str(path))
    assert len(x_train) + len(x_test) == 9  # la ligne incomplète est supprimée


def test_prepare_data_file_not_found():
    with pytest.raises(FileNotFoundError):
        prepare_data("fichier_inexistant.csv")


# ---------- train_model ----------
def test_train_model(small_data):
    x_train, y_train = small_data
    model = train_model(x_train, y_train)
    assert isinstance(model, RandomForestClassifier)
    assert len(model.predict(x_train)) == len(y_train)


def test_train_model_empty_data():
    with pytest.raises(ValueError):
        train_model(np.empty((0, 2)), np.array([]))


# ---------- evaluate_model ----------
def test_evaluate_model(small_data):
    x_train, y_train = small_data
    model = train_model(x_train, y_train)
    accuracy = evaluate_model(model, x_train, y_train)
    assert 0 <= accuracy <= 1


def test_evaluate_model_wrong_number_of_features(small_data):
    x_train, y_train = small_data
    model = train_model(x_train, y_train)
    with pytest.raises(ValueError):
        evaluate_model(model, np.array([[1, 2, 3]]), np.array([0]))


# ---------- save_model / load_model ----------
def test_save_and_load_model(small_data, tmp_path):
    x_train, y_train = small_data
    model = train_model(x_train, y_train)
    path = tmp_path / "model.joblib"
    save_model(model, str(path))
    assert path.exists()
    loaded = load_model(str(path))
    assert (model.predict(x_train) == loaded.predict(x_train)).all()


def test_load_model_missing_file():
    with pytest.raises(FileNotFoundError):
        load_model("modele_inexistant.joblib")
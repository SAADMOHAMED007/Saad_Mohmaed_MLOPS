
import sys
from pathlib import Path

import numpy as np

# Ajouter la racine du projet au chemin Python
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from model_pipeline import train_model, evaluate_model


def test_train_model():
    x_train = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5],
        [5, 6],
        [6, 7],
    ])

    y_train = np.array([0, 0, 0, 1, 1, 1])

    model = train_model(x_train, y_train)

    assert model is not None

    predictions = model.predict(x_train)

    assert len(predictions) == len(y_train)


def test_evaluate_model():
    x_train = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5],
        [5, 6],
        [6, 7],
    ])

    y_train = np.array([0, 0, 0, 1, 1, 1])

    model = train_model(x_train, y_train)

    accuracy = evaluate_model(model, x_train, y_train)

    assert 0 <= accuracy <= 1

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib


def prepare_data(data_path="Churn_Modelling.csv"):
    """Charge le CSV, nettoie, encode, découpe et normalise les données."""
    encoder = LabelEncoder()
    data = pd.read_csv(data_path)

    data = data.drop(["Surname", "Geography"], axis=1)
    data["Gender"] = encoder.fit_transform(data["Gender"])
    data = data.dropna()

    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    joblib.dump(scaler, "scaler.joblib")
    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train):
    """Entraîne un RandomForest et retourne le modèle."""
    model = RandomForestClassifier(n_estimators=100, random_state=1)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Calcule et affiche l'accuracy."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")
    return accuracy


def predict(features, model_path="model.joblib"):
    """Charge le modèle et effectue des prédictions."""
    model = joblib.load(model_path)
    return model.predict(features)


def save_model(model, model_path="model.joblib"):
    """Sauvegarde le modèle."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """Charge le modèle sauvegardé."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model

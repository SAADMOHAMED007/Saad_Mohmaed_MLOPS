import os
import shutil
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    prepare_prediction_data,
    predict,
)

# ==================================================
# FICHIERS CONCERNES PAR LES CONTROLES DE QUALITE
# ==================================================

SOURCE_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]

# Fichiers et dossiers générés par le pipeline (supprimés par le flow clean)
GENERATED_FILES = [
    "model.joblib",
    "scaler.joblib",
    "predictions.csv",
]
GENERATED_DIRS = [
    "__pycache__",
    ".pytest_cache",
]


# ==================================================
# 0. RECUPERATION DU PROJET DEPUIS GIT
# ==================================================


@task(name="Synchroniser le dépôt Git")
def sync_repo_task():
    # Vérifie si on est déjà dans un dépôt Git
    inside_repo = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
    )

    if inside_repo.returncode == 0:
        # Dépôt déjà présent : mise à jour (sans écraser le travail local)
        subprocess.run(
            ["git", "pull", "--ff-only", "origin", "main"],
            check=True,
        )
    else:
        # Dépôt absent : clonage depuis l'URL définie dans l'environnement
        repo_url = os.environ.get("GIT_REPO_URL")
        if not repo_url:
            raise RuntimeError(
                "Aucun dépôt Git trouvé et la variable GIT_REPO_URL est absente."
            )
        subprocess.run(
            ["git", "clone", repo_url, "projet_clone"],
            check=True,
        )


# ==================================================
# 1. INSTALLATION DES DEPENDANCES
# ==================================================


@task(name="Installation des dépendances")
def install_dependencies_task():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements.txt",
        ],
        check=True,
    )


# ==================================================
# 2. FORMATAGE DU CODE
# ==================================================


@task(name="Formatage du code")
def formatting_task():
    subprocess.run(
        [sys.executable, "-m", "black"] + SOURCE_FILES,
        check=True,
    )


# ==================================================
# 3. QUALITE DU CODE
# ==================================================


@task(name="Vérification de la qualité du code")
def code_quality_task():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "flake8",
            "--max-line-length=88",
        ]
        + SOURCE_FILES,
        check=True,
    )


# ==================================================
# 4. ANALYSE DE SECURITE
# ==================================================


@task(name="Analyse de sécurité")
def security_task():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "bandit",
            "-ll",
        ]
        + SOURCE_FILES,
        check=True,
    )


# ==================================================
# 5. TESTS UNITAIRES
# ==================================================


@task(name="Exécution des tests unitaires")
def unit_tests_task():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "tests",
        ],
        check=True,
    )


# ==================================================
# FLOW CODE : VERIFICATION DU CODE (webhook ou manuel)
# ==================================================


@flow(name="code")
def code_flow():
    sync_repo_task()
    install_dependencies_task()
    formatting_task()
    code_quality_task()
    security_task()
    unit_tests_task()


# ==================================================
# FLOW INSTALL : INSTALLATION (manuel uniquement)
# ==================================================


@flow(name="install")
def install_flow():
    install_dependencies_task()


# ==================================================
# 6. PREPARATION DES DONNEES
# ==================================================


@task(name="Préparer les données")
def prepare_data_task():
    return prepare_data()


# ==================================================
# 7. ENTRAINEMENT DU MODELE
# ==================================================


@task(name="Entraîner le modèle")
def train_model_task(data):
    x_train, x_test, y_train, y_test = data

    model = train_model(x_train, y_train)

    return model, x_test, y_test


# ==================================================
# 8. SAUVEGARDE DU MODELE
# ==================================================


@task(name="Sauvegarder le modèle")
def save_model_task(model):
    save_model(model, "model.joblib")

    return model


# ==================================================
# 9. CHARGEMENT DU MODELE
# ==================================================


@task(name="Charger le modèle")
def load_model_task():
    return load_model("model.joblib")


# ==================================================
# 10. EVALUATION DU MODELE
# ==================================================


@task(name="Évaluer le modèle")
def evaluate_model_task(model, x_test, y_test):
    accuracy = evaluate_model(model, x_test, y_test)

    print(f"Accuracy du modèle : {accuracy}")

    return accuracy


# ==================================================
# FLOW ALL : PIPELINE COMPLET (chaque nuit à 2h)
# ==================================================


@flow(name="all")
def all_flow():

    # Récupération du projet depuis Git (toujours en premier)
    sync_repo_task()

    # Contrôle du code : si une étape échoue, le pipeline s'arrête
    install_dependencies_task()
    formatting_task()
    code_quality_task()
    security_task()
    unit_tests_task()

    # Préparation des données
    data = prepare_data_task()

    # Entraînement
    model, x_test, y_test = train_model_task(data)

    # Sauvegarde
    save_model_task(model)

    # Evaluation
    evaluate_model_task(model, x_test, y_test)


# ==================================================
# FLOW TRAIN : REENTRAINEMENT (chaque lundi à 3h)
# ==================================================


@flow(name="train")
def train_flow():

    # Préparation des données
    data = prepare_data_task()

    # Entraînement
    model, x_test, y_test = train_model_task(data)

    # Sauvegarde du nouveau modèle
    save_model_task(model)

    # Evaluation du nouveau modèle
    evaluate_model_task(model, x_test, y_test)

    return model


# ==================================================
# FLOW EVALUATE : EVALUATION DU MODELE EXISTANT
# ==================================================


@flow(name="evaluate")
def evaluate_flow():

    data = prepare_data_task()

    _, x_test, y_test = data

    model = load_model_task()

    evaluate_model_task(model, x_test, y_test)


# ==================================================
# 11. PREPARATION DES DONNEES DE PREDICTION
# ==================================================


@task(name="Préparer les données de prédiction")
def prepare_prediction_task():

    features, identifiers = prepare_prediction_data()

    return features, identifiers


# ==================================================
# 12. EFFECTUER LES PREDICTIONS
# ==================================================


@task(name="Effectuer les prédictions")
def predict_task(features):

    predictions = predict(features, "model.joblib")

    return predictions


# ==================================================
# 13. SAUVEGARDER LES PREDICTIONS
# ==================================================


@task(name="Sauvegarder les prédictions")
def save_predictions_task(predictions, identifiers):

    results = identifiers.copy()

    results["Prediction"] = predictions

    results.to_csv(
        "predictions.csv",
        index=False,
    )

    print("Prédictions sauvegardées dans predictions.csv")

    return results


# ==================================================
# FLOW PREDICT : PREDICTION AUTOMATIQUE (chaque heure)
# ==================================================


@flow(name="predict")
def predict_flow():

    # Préparer les nouvelles données
    features, identifiers = prepare_prediction_task()

    # Effectuer les prédictions
    predictions = predict_task(features)

    # Sauvegarder les résultats
    results = save_predictions_task(
        predictions,
        identifiers,
    )

    return results


# ==================================================
# 14. NETTOYAGE DES FICHIERS GENERES
# ==================================================


@task(name="Nettoyer les fichiers générés")
def clean_task():

    for name in GENERATED_FILES:
        path = Path(name)
        if path.exists():
            path.unlink()
            print(f"Fichier supprimé : {name}")

    for name in GENERATED_DIRS:
        shutil.rmtree(name, ignore_errors=True)
        print(f"Dossier nettoyé : {name}")


# ==================================================
# FLOW CLEAN : NETTOYAGE (manuel uniquement)
# ==================================================


@flow(name="clean")
def clean_flow():
    clean_task()


# ==================================================
# EXECUTION DEPUIS LE TERMINAL
# ==================================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="MLOps - Gestion des pipelines Machine Learning"
    )

    parser.add_argument(
        "--flow",
        choices=[
            "all",
            "train",
            "entrainement",
            "evaluate",
            "predict",
            "code",
            "install",
            "clean",
        ],
        required=True,
        help="Flow à exécuter",
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow in ("train", "entrainement"):
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()

    elif args.flow == "predict":
        predict_flow()

    elif args.flow == "code":
        code_flow()

    elif args.flow == "install":
        install_flow()

    elif args.flow == "clean":
        clean_flow()

import subprocess
import sys

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

# Fichiers concernés par les contrôles de qualité et de sécurité
SOURCE_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]


# --------------------------------------------------
# INSTALLATION DES DEPENDANCES
# --------------------------------------------------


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


# --------------------------------------------------
# ETAPE 1 : FORMATAGE
# --------------------------------------------------


@task(name="Formatage du code")
def formatting_task():
    subprocess.run(
        [sys.executable, "-m", "black"] + SOURCE_FILES,
        check=True,
    )


# --------------------------------------------------
# ETAPE 2 : QUALITE DU CODE
# --------------------------------------------------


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


# --------------------------------------------------
# ETAPE 3 : SECURITE
# --------------------------------------------------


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


# --------------------------------------------------
# ETAPE 4 : TESTS UNITAIRES
# --------------------------------------------------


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


# --------------------------------------------------
# FLOW CODE
# --------------------------------------------------


@flow(name="code")
def code_flow():
    install_dependencies_task()
    formatting_task()
    code_quality_task()
    security_task()
    unit_tests_task()


# --------------------------------------------------
# PREPARATION ET ENTRAINEMENT
# --------------------------------------------------


@task(name="Préparer les données")
def prepare_data_task():
    return prepare_data()


@task(name="Entraîner le modèle")
def train_model_task(data):
    x_train, x_test, y_train, y_test = data
    model = train_model(x_train, y_train)
    return model, x_test, y_test


@task(name="Sauvegarder le modèle")
def save_model_task(model):
    save_model(model, "model.joblib")
    return model


@task(name="Charger le modèle")
def load_model_task():
    return load_model("model.joblib")


@task(name="Évaluer le modèle")
def evaluate_model_task(model, x_test, y_test):
    accuracy = evaluate_model(model, x_test, y_test)
    print(f"Accuracy du modèle : {accuracy}")
    return accuracy


# --------------------------------------------------
# FLOW ALL
# --------------------------------------------------


@flow(name="all")
def all_flow():
    # Les vérifications du code sont exécutées en premier
    code_flow()

    # Ensuite, préparation, entraînement, sauvegarde et évaluation
    data = prepare_data_task()
    model, x_test, y_test = train_model_task(data)
    save_model_task(model)
    evaluate_model_task(model, x_test, y_test)


# --------------------------------------------------
# FLOW TRAIN
# --------------------------------------------------


@flow(name="train")
def train_flow():
    data = prepare_data_task()
    model, x_test, y_test = train_model_task(data)
    return model


# --------------------------------------------------
# FLOW EVALUATE
# --------------------------------------------------


@flow(name="evaluate")
def evaluate_flow():
    data = prepare_data_task()
    _, x_test, y_test = data

    model = load_model_task()
    evaluate_model_task(model, x_test, y_test)


# --------------------------------------------------
# EXECUTION DEPUIS LE TERMINAL
# --------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--flow",
        choices=["all", "train", "entrainement", "evaluate", "code"],
        required=True,
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()
    elif args.flow in ("train", "entrainement"):
        train_flow()
    elif args.flow == "evaluate":
        evaluate_flow()
    elif args.flow == "code":
        code_flow()


from pathlib import Path
from prefect import flow


# Dossier contenant pipeline_prefect.py
PROJECT_DIR = Path(__file__).resolve().parent

# Charger les flows depuis le dossier local
all_flow = flow.from_source(
    source=str(PROJECT_DIR),
    entrypoint="pipeline_prefect.py:all_flow",
)

train_flow = flow.from_source(
    source=str(PROJECT_DIR),
    entrypoint="pipeline_prefect.py:train_flow",
)


if __name__ == "__main__":

    all_flow.deploy(
        name="ml-pipeline-all",
        work_pool_name="mlops-pool",
        cron="0 8 * * *",
        build=False,
        push=False,
    )

    train_flow.deploy(
        name="ml-pipeline-train",
        work_pool_name="mlops-pool",
        cron="0 9 * * *",
        build=False,
        push=False,
    )

    print("Les deux déploiements ont été créés avec succès.")

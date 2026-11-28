from pathlib import Path

from prefect import flow
from prefect.client.schemas.schedules import CronSchedule

PROJECT_DIR = Path(__file__).resolve().parent
TIMEZONE = "Africa/Tunis"
WORK_POOL = "mlops-pool"
ENTRYPOINT_FILE = "pipeline_prefect.py"


def load_flow(flow_function_name):
    """Charge un flow depuis pipeline_prefect.py à partir de son nom."""
    return flow.from_source(
        source=str(PROJECT_DIR),
        entrypoint=f"{ENTRYPOINT_FILE}:{flow_function_name}",
    )


# Chargement des sept flows
all_flow = load_flow("all_flow")
train_flow = load_flow("train_flow")
predict_flow = load_flow("predict_flow")
code_flow = load_flow("code_flow")
evaluate_flow = load_flow("evaluate_flow")
install_flow = load_flow("install_flow")
clean_flow = load_flow("clean_flow")


if __name__ == "__main__":

    # 1. Pipeline complet : tous les jours à 02:00
    all_flow.deploy(
        name="ml-pipeline-all",
        work_pool_name=WORK_POOL,
        schedules=[CronSchedule(cron="0 2 * * *", timezone=TIMEZONE)],
        build=False,
        push=False,
    )

    # 2. Réentraînement : chaque lundi à 03:00
    train_flow.deploy(
        name="ml-pipeline-train",
        work_pool_name=WORK_POOL,
        schedules=[CronSchedule(cron="0 3 * * 1", timezone=TIMEZONE)],
        build=False,
        push=False,
    )

    # 3. Prédiction : toutes les heures
    predict_flow.deploy(
        name="ml-pipeline-predict",
        work_pool_name=WORK_POOL,
        schedules=[CronSchedule(cron="0 * * * *", timezone=TIMEZONE)],
        build=False,
        push=False,
    )

    # 4. Vérification du code : aucun schedule (webhook GitHub ou manuel)
    code_flow.deploy(
        name="ml-pipeline-code",
        work_pool_name=WORK_POOL,
        schedules=[],
        build=False,
        push=False,
    )

    # 5. Évaluation : aucun schedule, lancement manuel
    evaluate_flow.deploy(
        name="ml-pipeline-evaluate",
        work_pool_name=WORK_POOL,
        schedules=[],
        build=False,
        push=False,
    )

    # 6. Installation : aucun schedule, lancement manuel
    install_flow.deploy(
        name="ml-pipeline-install",
        work_pool_name=WORK_POOL,
        schedules=[],
        build=False,
        push=False,
    )

    # 7. Nettoyage : aucun schedule, lancement manuel
    clean_flow.deploy(
        name="ml-pipeline-clean",
        work_pool_name=WORK_POOL,
        schedules=[],
        build=False,
        push=False,
    )

    print("Les sept déploiements ont été configurés.")
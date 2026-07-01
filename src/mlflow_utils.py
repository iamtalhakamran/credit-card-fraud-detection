


import mlflow
import mlflow.sklearn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
import os

EXPERIMENT_NAME = "credit-card-fraud-detection"


def setup_experiment():
    mlflow.set_experiment(EXPERIMENT_NAME)


def compute_metrics(y_true, y_pred, y_proba):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def log_confusion_matrix(y_true, y_pred, run_name: str, out_dir: str = "cm_artifacts"):
    os.makedirs(out_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {run_name}")

    path = os.path.join(out_dir, f"{run_name}_confusion_matrix.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()

    mlflow.log_artifact(path)


def log_run(model, model_name: str, params: dict, metrics: dict, y_true, y_pred):
    with mlflow.start_run(run_name=model_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        log_confusion_matrix(y_true, y_pred, model_name)
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            serialization_format="pickle"
        )
        print(f"Logged run: {model_name} | metrics: {metrics}")
"""Copy the production model out of MLflow so the dashboard can run anywhere."""
import json
from pathlib import Path

import joblib
import mlflow

MODEL_NAME = "loan-approval-pipeline"
OUTPUT = Path("dashboard")
OUTPUT.mkdir(exist_ok=True)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = mlflow.MlflowClient()
live = client.get_model_version_by_alias(MODEL_NAME, "production")
run = client.get_run(live.run_id)

model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@production")
joblib.dump(model, OUTPUT / "model.joblib")

info = {
    "name": live.tags["name"],
    "version": live.version,
    "threshold": float(run.data.params["threshold"]),
    "metrics": run.data.metrics,
    "gate_result": run.data.tags.get("gate_result", ""),
    "gate_notes": run.data.tags.get("gate_notes", ""),
}
(OUTPUT / "model_info.json").write_text(json.dumps(info, indent=2))
print(f"Exported {info['name']} (version {info['version']}) to {OUTPUT}/")
"""Read-only release gate. Do not train or change existing model artifacts."""
import hashlib
import importlib.metadata
from pathlib import Path
import sys

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

REQUIRED = ["online_shoppers_intention.csv", "model/rf_purchase_model.joblib", "model/kmeans_persona.joblib",
            "model/model_info.json", "model/test_predictions.csv", "model/persona_map.csv"]


def main():
    for name in REQUIRED:
        file = APP / name
        if not file.is_file() or file.stat().st_size == 0:
            raise SystemExit(f"Missing/empty artifact: {name}")
        h = hashlib.sha256(file.read_bytes()).hexdigest()
        print(f"{h}  {name}")
    version = importlib.metadata.version("scikit-learn")
    if version != "1.9.1":
        raise SystemExit(f"Expected scikit-learn 1.9.1, got {version}; reinstall requirements.")
    from core import Engine, EXAMPLES
    engine = Engine()
    for name, sample in EXAMPLES.items():
        result = engine.analyze(sample)
        print(f"{name}: score={result['probability']:.6f}, label={result['label']}, persona={result['persona']['name']}")
    print("Preflight passed: artifacts and real inference OK.")


if __name__ == "__main__":
    main()

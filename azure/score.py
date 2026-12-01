import json
import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

_predictor = None
_lock = threading.Lock()


def init():
    global _predictor
    from venn_lab.training import Predictor

    root = Path(os.environ["AZUREML_MODEL_DIR"])
    candidates = list(root.rglob("model.json"))
    if len(candidates) != 1:
        raise ValueError("Expected exactly one Venn Lab model bundle")
    _predictor = Predictor(candidates[0].parent, device="cpu", offline=True)


def run(raw_data):
    payload = json.loads(raw_data) if isinstance(raw_data, (str, bytes)) else raw_data
    with _lock:
        return _predictor.predict(payload["texts"])

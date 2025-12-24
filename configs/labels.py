import yaml
from pathlib import Path

with open(Path(__file__).parent / "labels.yaml", "r") as f:
    LABEL_MAP = yaml.safe_load(f)["LABEL_MAP"]

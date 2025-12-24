import yaml
import os

class RuleEngine:
    """
    Rule-based engine for classifying PCB candidates based on measured features.
    Expects a YAML file with per-class rules. Example format:

    transformer:
      area:
        min: 50
        max: 5000
      height:
        min: 20
        max: 400
      solidity:
        min: 0.3

    capacitor:
      area:
        min: 10
        max: 2000
      height:
        min: 5
        max: 200
    """
    def __init__(self, threshold_path):
        if not os.path.exists(threshold_path):
            raise FileNotFoundError(f"Rules YAML not found: {threshold_path}")
        with open(threshold_path, "r") as f:
            self.rules = yaml.safe_load(f) or {}

    def _match(self, class_name, feats):
        rule = self.rules.get(class_name)
        if rule is None:
            return False

        for feat_name, cond in rule.items():
            value = feats.get(feat_name)
            if value is None:
                return False

            if "min" in cond and value < cond["min"]:
                return False
            if "max" in cond and value > cond["max"]:
                return False

        return True

    def classify(self, feats, priority=None):
        """
        Classify a single feature dict.
        - feats: dict of feature_name -> numeric value
        - priority: optional list of class names to try in order; if None, use order from rules file
        Returns class name or "unknown".
        """
        if feats is None:
            return "unknown"

        if priority is None:
            priority = list(self.rules.keys())

        for cls in priority:
            if self._match(cls, feats):
                return cls

        return "unknown"
from collections import defaultdict

def compute_metrics(results):
    """
    results[class] = {"tp": int, "fp": int, "fn": int}
    """
    metrics = {}

    for cls, v in results.items():
        tp, fp, fn = v["tp"], v["fp"], v["fn"]

        precision = tp / (tp + fp) if tp + fp > 0 else 0
        recall    = tp / (tp + fn) if tp + fn > 0 else 0
        f1        = 2 * precision * recall / (precision + recall) if precision + recall else 0

        metrics[cls] = {
            "precision": precision,
            "recall": recall,
            "f1": f1
        }

    return metrics

import pandas as pd

def build_confusion(matches, unmatched_gt, unmatched_pred, classes):
    matrix = pd.DataFrame(0, index=classes, columns=classes + ["miss"])

    for gt, pred, _ in matches:
        matrix.loc[gt["label"], pred["label"]] += 1

    for gt in unmatched_gt:
        matrix.loc[gt["label"], "miss"] += 1

    return matrix

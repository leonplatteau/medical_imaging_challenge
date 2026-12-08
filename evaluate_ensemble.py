from sklearn.metrics import roc_curve, auc
import numpy as np

def calculate_pauc(y_true, y_prob, min_tpr=0.80):
    y_true = 1 - np.asarray(y_true)
    y_prob = 1 - np.asarray(y_prob)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    max_fpr = 1 - min_tpr

    stop = np.searchsorted(fpr, max_fpr, side="right")
    tpr_at_max_fpr = np.interp(
        max_fpr,
        fpr[stop - 1:stop + 1],
        tpr[stop - 1:stop + 1]
    )

    partial_fpr = np.append(fpr[:stop], max_fpr)
    partial_tpr = np.append(tpr[:stop], tpr_at_max_fpr)

    return auc(partial_fpr, partial_tpr)


y_true = combined["target_resnet"]

print("ResNet18:", calculate_pauc(
    y_true, combined["resnet_probability"]
))

print("CatBoost:", calculate_pauc(
    y_true, combined["catboost_probability"]
))

print("Ensemble:", calculate_pauc(
    y_true, combined["target"]
))
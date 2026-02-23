import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, matthews_corrcoef,
    cohen_kappa_score, balanced_accuracy_score
)


def get_metrics_for_binary_classifier(y_true, y_pred, positive_class=1):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    unique_true = np.unique(y_true)
    unique_pred = np.unique(y_pred)

    if len(unique_true) < 2 or len(unique_pred) < 2:
        tn, fp, fn, tp = 0, 0, 0, 0

        accuracy = accuracy_score(y_true, y_pred)
        balanced_acc = balanced_accuracy_score(y_true, y_pred)

        try:
            precision = precision_score(y_true, y_pred, zero_division=0)
        except:
            precision = 0

        try:
            recall = recall_score(y_true, y_pred, zero_division=0)
        except:
            recall = 0

        try:
            f1 = f1_score(y_true, y_pred, zero_division=0)
        except:
            f1 = 0

        specificity = 0
        mcc = 0
        kappa = 0

        cm = np.array([[np.sum((y_true != positive_class) & (y_pred != positive_class)),
                        np.sum((y_true != positive_class) & (y_pred == positive_class))],
                       [np.sum((y_true == positive_class) & (y_pred != positive_class)),
                        np.sum((y_true == positive_class) & (y_pred == positive_class))]])

        tn, fp, fn, tp = cm.ravel()

    else:
        accuracy = accuracy_score(y_true, y_pred)
        balanced_acc = balanced_accuracy_score(y_true, y_pred)

        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()

        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

        mcc = matthews_corrcoef(y_true, y_pred)
        kappa = cohen_kappa_score(y_true, y_pred)

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0  # Sensitivity/Recall
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0  # Specificity
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0  # Precision
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0  # False Negative Rate

    false_positives = np.where((y_pred == positive_class) & (y_true != positive_class))[0]
    false_negatives = np.where((y_pred != positive_class) & (y_true == positive_class))[0]
    true_positives = np.where((y_pred == positive_class) & (y_true == positive_class))[0]
    true_negatives = np.where((y_pred != positive_class) & (y_true != positive_class))[0]

    metrics = {
        "metrics": {
            "accuracy": float(accuracy),
            "balanced_accuracy": float(balanced_acc),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "specificity": float(specificity),
            "mcc": float(mcc),
            "kappa": float(kappa),
            "error_rate": float(1 - accuracy),

            "true_positive_rate": float(tpr),
            "true_negative_rate": float(tnr),
            "positive_predictive_value": float(ppv),
            "negative_predictive_value": float(npv),
            "false_positive_rate": float(fpr),
            "false_negative_rate": float(fnr),
        },

        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "matrix": cm.tolist()
        },

        "counts": {
            "total": len(y_true),
            "positive_class": int(np.sum(y_true == positive_class)),
            "negative_class": int(np.sum(y_true != positive_class)),
            "predicted_positive": int(np.sum(y_pred == positive_class)),
            "predicted_negative": int(np.sum(y_pred != positive_class)),
            "correct": int(np.sum(y_true == y_pred)),
            "false_positives": len(false_positives),
            "false_negatives": len(false_negatives),
            "true_positives": len(true_positives),
            "true_negatives": len(true_negatives),
        },

        "data_info": {
            "n_samples": len(y_true),
            "positive_class": positive_class,
            "class_distribution": {
                "negative": int(np.sum(y_true != positive_class)),
                "positive": int(np.sum(y_true == positive_class))
            },
            "y_mean": float(np.mean(y_true == positive_class)),
        }
    }

    return metrics
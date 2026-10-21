import torch
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

def cal_rocauc(y_true, y_pred):
    """
    Calculate ROC-AUC for multi-task prediction.
    y_true: (N, num_tasks), contains NaN for missing labels
    y_pred: (N, num_tasks), probabilities (logits passed through sigmoid usually, but roc_auc_score can handle raw scores? No, usually probabilities or ranking scores)

    If y_pred are logits, make sure to apply sigmoid before passing here if the library expects probabilities?
    sklearn roc_auc_score: "Target scores, can either be probability estimates of the positive class, confidence values, or non-thresholded measure of decisions."
    So logits are technically fine for ranking, but probabilities are safer.
    """
    rocauc_list = []
    num_tasks = y_true.shape[1]

    for i in range(num_tasks):
        # Extract valid labels (not NaN)
        # Note: y_true is likely a numpy array here based on usage in MINER
        if isinstance(y_true, torch.Tensor):
            y_true_task = y_true[:, i].cpu().numpy()
            y_pred_task = y_pred[:, i].cpu().numpy()
        else:
            y_true_task = y_true[:, i]
            y_pred_task = y_pred[:, i]

        valid_mask = ~np.isnan(y_true_task)
        if valid_mask.sum() == 0:
            rocauc_list.append(np.nan)
            continue

        # Check if there is only one class present
        if len(np.unique(y_true_task[valid_mask])) < 2:
             rocauc_list.append(np.nan)
             continue

        try:
            auc = roc_auc_score(y_true_task[valid_mask], y_pred_task[valid_mask])
            rocauc_list.append(auc)
        except:
            rocauc_list.append(np.nan)

    return np.array(rocauc_list)

def cal_aup(y_true, y_pred):
    """
    Calculate AUPR (Average Precision) for multi-task prediction.
    """
    aup_list = []
    num_tasks = y_true.shape[1]

    for i in range(num_tasks):
        if isinstance(y_true, torch.Tensor):
            y_true_task = y_true[:, i].cpu().numpy()
            y_pred_task = y_pred[:, i].cpu().numpy()
        else:
            y_true_task = y_true[:, i]
            y_pred_task = y_pred[:, i]

        valid_mask = ~np.isnan(y_true_task)
        if valid_mask.sum() == 0:
            aup_list.append(np.nan)
            continue

        if len(np.unique(y_true_task[valid_mask])) < 2:
             aup_list.append(np.nan)
             continue

        try:
            aup = average_precision_score(y_true_task[valid_mask], y_pred_task[valid_mask])
            aup_list.append(aup)
        except:
            aup_list.append(np.nan)

    return np.array(aup_list)

"""Result-file schema (plan Section 7, updated for paper Section 5).

One row per (dataset, repeat, fold, selector, classifier, mode), written to
results/{dataset_id}/{selector}__{classifier}.csv.
"""

COLUMNS = [
    "dataset_id", "repeat", "fold", "seed", "selector", "classifier", "mode",
    "n_train", "n_test", "p", "K_after_filter", "ir_after_filter",
    "n_selected_union", "mean_n_selected_per_class",
    "macro_f1", "balanced_acc", "minority_recall", "mcc",
    "auc_ovo_macro", "auprc_ovr_macro", "log_loss", "ece",
    "selection_time_s", "train_time_s", "predict_time_s",
    "selected_union_json", "selected_per_class_json",
    "package_versions_hash", "git_commit", "hostname", "status",
]

# Metrics that must lie in [0, 1] when present (NaN allowed where documented).
UNIT_INTERVAL = ["macro_f1", "balanced_acc", "minority_recall", "auc_ovo_macro", "auprc_ovr_macro", "ece"]
# MCC lies in [-1, 1]; log loss is non-negative.
MODES = {"U", "E", "global"}
STATUSES = {"ok", "did_not_finish", "error"}

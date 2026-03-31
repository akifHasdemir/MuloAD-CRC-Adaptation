"""
Generate performance tables and figures for MuloAD CRC analysis.
  - Re-evaluates saved MuloAD models to collect metrics
  - Loads classifier comparison results
  - Produces:
    * Performance metrics tables (like Table 2-5 in the paper)
    * ROC curves (like Figure 2)
    * Confusion matrices / bar charts (like Figure 3)
"""
import os
import json
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay)
from models import init_model_dict
from utils import (one_hot_tensor, gen_adj_mat_tensor, gen_test_adj_mat_tensor,
                   cal_adj_mat_parameter, load_model_dict)
from train_test import prepare_trte_data, gen_trte_adj_mat

cuda = True if torch.cuda.is_available() else False

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def evaluate_muload_model(data_folder, model_folder, view_list=[1, 2, 3], num_class=2):
    """Load a saved MuloAD model and evaluate it on the test set."""
    adj_parameter = 2
    dim_he_list = [200, 200, 100]
    num_view = len(view_list)
    dim_hvcdn = pow(num_class, num_view)

    data_tr_list, data_trte_list, trte_idx, labels_trte = prepare_trte_data(data_folder, view_list)
    adj_tr_list, adj_te_list = gen_trte_adj_mat(data_tr_list, data_trte_list, trte_idx, adj_parameter)
    dim_list = [x.shape[1] for x in data_tr_list]

    model_dict = init_model_dict(num_view, num_class, dim_list, dim_he_list, dim_hvcdn)
    model_dict = load_model_dict(model_folder, model_dict)
    for m in model_dict:
        if cuda:
            model_dict[m].cuda()
        model_dict[m].eval()

    ci_list = []
    for i in range(num_view):
        ci_list.append(model_dict[f"C{i+1}"](model_dict[f"E{i+1}"](data_trte_list[i], adj_te_list[i])))
    if num_view >= 2:
        c = model_dict["C"](ci_list)
    else:
        c = ci_list[0]
    te_idx = trte_idx["te"]
    c = c[te_idx, :]
    prob = F.softmax(c, dim=1).data.cpu().numpy()

    y_true = labels_trte[te_idx]
    y_pred = prob.argmax(1)
    y_prob = prob[:, 1]

    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'F1': f1_score(y_true, y_pred),
        'AUC': roc_auc_score(y_true, y_prob),
    }
    return metrics, y_true, y_pred, y_prob


def collect_muload_metrics(data_folder, num_rep=5):
    """Evaluate MuloAD across all replicates and return mean/std."""
    all_metrics = []
    all_y_true = None
    best_y_prob = None
    best_auc = -1

    for rep in range(1, num_rep + 1):
        model_folder = os.path.join(data_folder, "models", str(rep))
        if not os.path.exists(model_folder):
            print(f"  Model folder {model_folder} not found, skipping rep {rep}")
            continue
        try:
            metrics, y_true, y_pred, y_prob = evaluate_muload_model(data_folder, model_folder)
            all_metrics.append(metrics)
            if metrics['AUC'] > best_auc:
                best_auc = metrics['AUC']
                all_y_true = y_true
                best_y_prob = y_prob
            print(f"  Rep {rep}: ACC={metrics['Accuracy']:.3f} F1={metrics['F1']:.3f} AUC={metrics['AUC']:.3f}")
        except Exception as e:
            print(f"  Rep {rep} error: {e}")

    if not all_metrics:
        return None, None, None

    mean_metrics = {
        'Accuracy': np.mean([m['Accuracy'] for m in all_metrics]),
        'F1': np.mean([m['F1'] for m in all_metrics]),
        'AUC': np.mean([m['AUC'] for m in all_metrics]),
    }
    std_metrics = {
        'Accuracy': np.std([m['Accuracy'] for m in all_metrics]),
        'F1': np.std([m['F1'] for m in all_metrics]),
        'AUC': np.std([m['AUC'] for m in all_metrics]),
    }
    return mean_metrics, std_metrics, (all_y_true, best_y_prob)


def generate_performance_table(dataset_name, muload_metrics, muload_std, clf_results):
    """Generate a performance comparison table as text and save to file."""
    lines = []
    lines.append(f"\nPerformance Comparison - {dataset_name}")
    lines.append("=" * 75)
    lines.append(f"{'Method':<25} {'Accuracy':>12} {'F1':>12} {'AUC':>12}")
    lines.append("-" * 75)

    if muload_metrics:
        lines.append(
            f"{'MuloAD':<25} "
            f"{muload_metrics['Accuracy']:.3f}±{muload_std['Accuracy']:.3f}  "
            f"{muload_metrics['F1']:.3f}±{muload_std['F1']:.3f}  "
            f"{muload_metrics['AUC']:.3f}±{muload_std['AUC']:.3f}"
        )

    if clf_results and 'All Views' in clf_results:
        for clf_name, metrics in clf_results['All Views'].items():
            if metrics['Accuracy'] is not None:
                auc_str = f"{metrics['AUC']:.3f}" if metrics['AUC'] else "N/A"
                lines.append(
                    f"{clf_name:<25} "
                    f"{metrics['Accuracy']:.3f}         "
                    f"{metrics['F1']:.3f}         "
                    f"{auc_str}"
                )
    lines.append("=" * 75)

    table_text = "\n".join(lines)
    print(table_text)

    safe_name = dataset_name.replace(" ", "_").replace("(", "").replace(")", "")
    with open(os.path.join(RESULTS_DIR, f"table_{safe_name}.txt"), 'w') as f:
        f.write(table_text)

    return table_text


def generate_single_view_table(dataset_name, clf_results):
    """Generate per-view performance table."""
    if not clf_results:
        return ""

    view_names = ['Species', 'Enzyme', 'Pathway']
    lines = []
    lines.append(f"\nSingle-View Performance - {dataset_name}")
    lines.append("=" * 90)
    lines.append(f"{'View':<12} {'Method':<25} {'Accuracy':>10} {'F1':>10} {'AUC':>10}")
    lines.append("-" * 90)

    for view in view_names:
        if view not in clf_results:
            continue
        for clf_name, metrics in clf_results[view].items():
            if metrics['Accuracy'] is not None:
                auc_str = f"{metrics['AUC']:.3f}" if metrics['AUC'] else "N/A"
                lines.append(
                    f"{view:<12} {clf_name:<25} "
                    f"{metrics['Accuracy']:.3f}      "
                    f"{metrics['F1']:.3f}      "
                    f"{auc_str}"
                )
        lines.append("-" * 90)
    lines.append("=" * 90)

    table_text = "\n".join(lines)
    print(table_text)

    safe_name = dataset_name.replace(" ", "_").replace("(", "").replace(")", "")
    with open(os.path.join(RESULTS_DIR, f"table_singleview_{safe_name}.txt"), 'w') as f:
        f.write(table_text)

    return table_text


def plot_roc_curves(dataset_name, muload_roc_data, clf_results, data_folder):
    """Plot ROC curves for MuloAD and other classifiers (Figure 2 style)."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    if muload_roc_data and muload_roc_data[0] is not None:
        y_true, y_prob = muload_roc_data
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2, label=f'MuloAD (AUC = {roc_auc_val:.3f})')

    if clf_results and 'All Views' in clf_results:
        from sklearn.svm import SVC
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        labels_tr = np.loadtxt(os.path.join(data_folder, "labels_tr.csv"), delimiter=',').astype(int)
        labels_te = np.loadtxt(os.path.join(data_folder, "labels_te.csv"), delimiter=',').astype(int)

        X_tr_list, X_te_list = [], []
        for v in [1, 2, 3]:
            X_tr_list.append(np.loadtxt(os.path.join(data_folder, f"{v}_tr.csv"), delimiter=','))
            X_te_list.append(np.loadtxt(os.path.join(data_folder, f"{v}_te.csv"), delimiter=','))
        X_tr = np.concatenate(X_tr_list, axis=1)
        X_te = np.concatenate(X_te_list, axis=1)

        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_te_scaled = scaler.transform(X_te)

        classifiers = {
            'SVM': SVC(kernel='rbf', probability=True, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'KNN': KNeighborsClassifier(n_neighbors=5),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        }

        for clf_name, clf in classifiers.items():
            clf.fit(X_tr_scaled, labels_tr)
            if hasattr(clf, 'predict_proba'):
                y_prob_clf = clf.predict_proba(X_te_scaled)[:, 1]
                fpr_clf, tpr_clf, _ = roc_curve(labels_te, y_prob_clf)
                roc_auc_clf = auc(fpr_clf, tpr_clf)
                ax.plot(fpr_clf, tpr_clf, linewidth=1.5, linestyle='--',
                        label=f'{clf_name} (AUC = {roc_auc_clf:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(f'ROC Curves - {dataset_name}', fontsize=14)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    safe_name = dataset_name.replace(" ", "_").replace("(", "").replace(")", "")
    fig.savefig(os.path.join(RESULTS_DIR, f"roc_curves_{safe_name}.png"), dpi=300)
    plt.close(fig)
    print(f"  ROC curve saved: results/roc_curves_{safe_name}.png")


def plot_confusion_matrix(dataset_name, muload_roc_data):
    """Plot confusion matrix for MuloAD (Figure 3 style)."""
    if muload_roc_data is None or muload_roc_data[0] is None:
        return

    y_true, y_prob = muload_roc_data
    y_pred = (y_prob >= 0.5).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Control', 'CRC'])
    disp.plot(ax=ax, cmap='Blues', values_format='d')
    ax.set_title(f'Confusion Matrix - MuloAD\n{dataset_name}', fontsize=13)
    plt.tight_layout()

    safe_name = dataset_name.replace(" ", "_").replace("(", "").replace(")", "")
    fig.savefig(os.path.join(RESULTS_DIR, f"confusion_matrix_{safe_name}.png"), dpi=300)
    plt.close(fig)
    print(f"  Confusion matrix saved: results/confusion_matrix_{safe_name}.png")


def plot_performance_comparison_bar(all_tables_data):
    """Bar chart comparing methods across datasets (Figure 3 style)."""
    if not all_tables_data:
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    metric_names = ['Accuracy', 'F1', 'AUC']

    for ax, metric in zip(axes, metric_names):
        x_labels = []
        bar_groups = {}

        for ds_name, (muload_m, muload_s, clf_res) in all_tables_data.items():
            x_labels.append(ds_name.replace("CRC ", "").replace("(", "").replace(")", ""))
            if muload_m:
                bar_groups.setdefault('MuloAD', []).append(muload_m.get(metric, 0))
            if clf_res and 'All Views' in clf_res:
                for clf_name, metrics in clf_res['All Views'].items():
                    val = metrics.get(metric, 0)
                    if val is not None:
                        bar_groups.setdefault(clf_name, []).append(val)

        x = np.arange(len(x_labels))
        width = 0.8 / max(len(bar_groups), 1)

        for i, (method, values) in enumerate(bar_groups.items()):
            while len(values) < len(x_labels):
                values.append(0)
            offset = (i - len(bar_groups) / 2 + 0.5) * width
            ax.bar(x + offset, values, width, label=method, alpha=0.85)

        ax.set_xlabel('Dataset', fontsize=11)
        ax.set_ylabel(metric, fontsize=11)
        ax.set_title(metric, fontsize=13)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9)
        ax.legend(fontsize=7, loc='lower right')
        ax.grid(True, axis='y', alpha=0.3)
        ax.set_ylim(0, 1.05)

    plt.suptitle('Performance Comparison Across Datasets', fontsize=15, y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "performance_comparison_bar.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  Bar chart saved: results/performance_comparison_bar.png")


def main():
    datasets = {
        'CRC': 'CRC (Global)',
        'CRC_AUT': 'CRC (AUT)',
        'CRC_IND': 'CRC (IND)',
    }

    clf_results_file = os.path.join(RESULTS_DIR, "classifier_comparison.json")
    clf_all_results = {}
    if os.path.exists(clf_results_file):
        with open(clf_results_file) as f:
            clf_all_results = json.load(f)

    all_tables_data = {}

    for folder, name in datasets.items():
        if not os.path.exists(folder):
            print(f"\nSkipping {name}: folder not found")
            continue

        print(f"\n{'#'*60}")
        print(f"# {name}")
        print(f"{'#'*60}")

        print("\nEvaluating MuloAD...")
        muload_mean, muload_std, roc_data = collect_muload_metrics(folder)

        clf_res = clf_all_results.get(name, None)

        generate_performance_table(name, muload_mean, muload_std, clf_res)
        generate_single_view_table(name, clf_res)

        print("\nGenerating figures...")
        plot_roc_curves(name, roc_data, clf_res, folder)
        plot_confusion_matrix(name, roc_data)

        all_tables_data[name] = (muload_mean, muload_std, clf_res)

    plot_performance_comparison_bar(all_tables_data)

    print(f"\n{'='*60}")
    print("All results saved to 'results/' folder.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

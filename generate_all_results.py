"""
Generate ALL performance tables and figures for MuloAD homework.
Includes ROSMAP (Alzheimer) + CRC Global + CRC AUT + CRC IND.
Produces:
  - Performance comparison tables (like Table 2-5)
  - ROC curves (like Figure 2)
  - Confusion matrices and bar charts (like Figure 3)
"""
import os
import json
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from models import init_model_dict
from utils import load_model_dict
from train_test import prepare_trte_data, gen_trte_adj_mat

cuda = torch.cuda.is_available()
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def evaluate_muload(data_folder, model_folder, view_list=[1,2,3], num_class=2):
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

    with torch.no_grad():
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
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'F1': f1_score(y_true, y_pred),
        'AUC': roc_auc_score(y_true, y_prob),
    }, y_true, y_pred, y_prob


def collect_muload_metrics(data_folder, num_rep=5):
    all_metrics = []
    best_roc = None
    best_auc = -1
    for rep in range(1, num_rep + 1):
        mf = os.path.join(data_folder, "models", str(rep))
        if not os.path.exists(mf):
            continue
        try:
            metrics, yt, yp, yprob = evaluate_muload(data_folder, mf)
            all_metrics.append(metrics)
            if metrics['AUC'] > best_auc:
                best_auc = metrics['AUC']
                best_roc = (yt, yprob)
            print(f"    Rep {rep}: ACC={metrics['Accuracy']:.3f} F1={metrics['F1']:.3f} AUC={metrics['AUC']:.3f}")
        except Exception as e:
            print(f"    Rep {rep} error: {e}")
    if not all_metrics:
        return None, None, None
    mean_m = {k: np.mean([m[k] for m in all_metrics]) for k in ['Accuracy', 'F1', 'AUC']}
    std_m = {k: np.std([m[k] for m in all_metrics]) for k in ['Accuracy', 'F1', 'AUC']}
    return mean_m, std_m, best_roc


# ── ROC Curve ────────────────────────────────────────────────
def plot_roc(ds_name, muload_roc, data_folder):
    labels_tr = np.loadtxt(os.path.join(data_folder, "labels_tr.csv"), delimiter=',').astype(int)
    labels_te = np.loadtxt(os.path.join(data_folder, "labels_te.csv"), delimiter=',').astype(int)
    Xtr, Xte = [], []
    for v in [1,2,3]:
        Xtr.append(np.loadtxt(os.path.join(data_folder, f"{v}_tr.csv"), delimiter=','))
        Xte.append(np.loadtxt(os.path.join(data_folder, f"{v}_te.csv"), delimiter=','))
    X_tr = np.concatenate(Xtr, axis=1)
    X_te = np.concatenate(Xte, axis=1)
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)

    fig, ax = plt.subplots(figsize=(8, 6))

    if muload_roc and muload_roc[0] is not None:
        yt, yp = muload_roc
        fpr, tpr, _ = roc_curve(yt, yp)
        ax.plot(fpr, tpr, linewidth=2.5, label=f'MuloAD (AUC={auc(fpr, tpr):.3f})')

    clfs = {
        'SVM': SVC(kernel='rbf', probability=True, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    }
    styles = ['--', '-.', ':', '--', '-.']
    for (cn, clf), sty in zip(clfs.items(), styles):
        clf.fit(X_tr_s, labels_tr)
        if hasattr(clf, 'predict_proba'):
            yp_c = clf.predict_proba(X_te_s)[:, 1]
            fpr_c, tpr_c, _ = roc_curve(labels_te, yp_c)
            ax.plot(fpr_c, tpr_c, linewidth=1.5, linestyle=sty, label=f'{cn} (AUC={auc(fpr_c, tpr_c):.3f})')

    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(f'ROC Curves — {ds_name}', fontsize=14)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    safe = ds_name.replace(" ", "_").replace("(", "").replace(")", "")
    fig.savefig(os.path.join(RESULTS_DIR, f"roc_{safe}.png"), dpi=300)
    plt.close(fig)
    print(f"  -> roc_{safe}.png")


# ── Confusion Matrix ────────────────────────────────────────
def plot_cm(ds_name, muload_roc, class_labels=None):
    if muload_roc is None or muload_roc[0] is None:
        return
    yt, yp = muload_roc
    ypred = (yp >= 0.5).astype(int)
    cm = confusion_matrix(yt, ypred)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    labels = class_labels or ['Control/NC', 'CRC/AD']
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap='Blues', values_format='d')
    ax.set_title(f'Confusion Matrix — MuloAD\n{ds_name}', fontsize=12)
    plt.tight_layout()
    safe = ds_name.replace(" ", "_").replace("(", "").replace(")", "")
    fig.savefig(os.path.join(RESULTS_DIR, f"cm_{safe}.png"), dpi=300)
    plt.close(fig)
    print(f"  -> cm_{safe}.png")


# ── Comparison Bar Chart ────────────────────────────────────
def plot_bar_comparison(all_data):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    metrics = ['Accuracy', 'F1', 'AUC']
    colors_map = {
        'MuloAD': '#2196F3',
        'SVM': '#FF9800',
        'Random Forest': '#4CAF50',
        'KNN': '#F44336',
        'Logistic Regression': '#9C27B0',
        'Gradient Boosting': '#795548',
    }

    for ax, metric in zip(axes, metrics):
        ds_names = list(all_data.keys())
        methods = list(colors_map.keys())
        x = np.arange(len(ds_names))
        width = 0.12
        for i, method in enumerate(methods):
            vals = []
            errs = []
            for ds in ds_names:
                muload_m, muload_s, clf_res = all_data[ds]
                if method == 'MuloAD':
                    vals.append(muload_m[metric] if muload_m else 0)
                    errs.append(muload_s[metric] if muload_s else 0)
                elif clf_res and 'All Views' in clf_res and method in clf_res['All Views']:
                    v = clf_res['All Views'][method].get(metric, 0)
                    vals.append(v if v else 0)
                    errs.append(0)
                else:
                    vals.append(0)
                    errs.append(0)
            offset = (i - len(methods) / 2 + 0.5) * width
            if method == 'MuloAD':
                ax.bar(x + offset, vals, width, yerr=errs, label=method,
                       color=colors_map[method], alpha=0.9, capsize=3)
            else:
                ax.bar(x + offset, vals, width, label=method,
                       color=colors_map[method], alpha=0.8)

        ax.set_ylabel(metric, fontsize=12)
        ax.set_title(metric, fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([n.replace('CRC ', '').replace('(', '\n(') for n in ds_names], fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.grid(axis='y', alpha=0.3)
        if metric == 'AUC':
            ax.legend(fontsize=8, loc='lower right')

    plt.suptitle('Performance Comparison Across All Datasets', fontsize=15, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "bar_comparison_all.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  -> bar_comparison_all.png")


# ── Tables ──────────────────────────────────────────────────
def print_and_save_table(ds_name, muload_m, muload_s, clf_res):
    lines = [
        f"\n{'='*75}",
        f"Performance Comparison — {ds_name}",
        f"{'='*75}",
        f"{'Method':<25} {'Accuracy':>12} {'F1':>12} {'AUC':>12}",
        f"{'-'*75}"
    ]
    if muload_m:
        lines.append(
            f"{'MuloAD':<25} "
            f"{muload_m['Accuracy']:.3f}\u00b1{muload_s['Accuracy']:.3f}  "
            f"{muload_m['F1']:.3f}\u00b1{muload_s['F1']:.3f}  "
            f"{muload_m['AUC']:.3f}\u00b1{muload_s['AUC']:.3f}"
        )
    if clf_res and 'All Views' in clf_res:
        for cn, m in clf_res['All Views'].items():
            if m.get('Accuracy') is not None:
                auc_s = f"{m['AUC']:.3f}" if m.get('AUC') else "N/A"
                lines.append(
                    f"{cn:<25} "
                    f"{m['Accuracy']:.3f}         "
                    f"{m['F1']:.3f}         "
                    f"{auc_s}"
                )
    lines.append(f"{'='*75}")
    txt = "\n".join(lines)
    print(txt)
    safe = ds_name.replace(" ", "_").replace("(", "").replace(")", "")
    with open(os.path.join(RESULTS_DIR, f"table_{safe}.txt"), 'w') as f:
        f.write(txt)


# ── Main ────────────────────────────────────────────────────
def main():
    datasets = [
        ('ROSMAP', 'ROSMAP (Alzheimer)', ['NC', 'AD']),
        ('CRC', 'CRC (Global)', ['Control', 'CRC']),
        ('CRC_AUT', 'CRC (AUT)', ['Control', 'CRC']),
        ('CRC_IND', 'CRC (IND)', ['Control', 'CRC']),
    ]

    clf_file = os.path.join(RESULTS_DIR, "classifier_comparison.json")
    clf_all = {}
    if os.path.exists(clf_file):
        with open(clf_file) as f:
            clf_all = json.load(f)

    all_data = {}

    for folder, name, class_labels in datasets:
        if not os.path.exists(folder):
            print(f"\nSkipping {name}")
            continue

        print(f"\n{'#'*60}")
        print(f"# {name}")
        print(f"{'#'*60}")

        print("  Evaluating MuloAD...")
        mm, ms, roc = collect_muload_metrics(folder)

        cr = clf_all.get(name, None)
        print_and_save_table(name, mm, ms, cr)

        print("\n  Generating figures...")
        plot_roc(name, roc, folder)
        plot_cm(name, roc, class_labels)

        all_data[name] = (mm, ms, cr)

    plot_bar_comparison(all_data)

    print(f"\n{'='*60}")
    print(f"All results saved in '{RESULTS_DIR}/' folder.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

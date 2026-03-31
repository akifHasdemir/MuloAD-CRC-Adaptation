"""
Compare MuloAD with traditional ML classifiers on CRC datasets.
Runs SVM, Random Forest, KNN, Logistic Regression, XGBoost
on the same train/test splits used by MuloAD.
"""
import os
import json
import numpy as np
import warnings
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
warnings.filterwarnings('ignore')

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


def load_muload_data(data_folder, view_list=[1, 2, 3]):
    """Load data in the same format MuloAD expects, return concatenated features."""
    try:
        labels_tr = np.loadtxt(os.path.join(data_folder, "labels_tr.csv"), delimiter=',')
    except Exception:
        import pandas as pd
        labels_tr = pd.read_csv(os.path.join(data_folder, "labels_tr.csv"), header=0).values.squeeze()
    try:
        labels_te = np.loadtxt(os.path.join(data_folder, "labels_te.csv"), delimiter=',')
    except Exception:
        import pandas as pd
        labels_te = pd.read_csv(os.path.join(data_folder, "labels_te.csv"), header=0).values.squeeze()
    labels_tr = labels_tr.astype(int)
    labels_te = labels_te.astype(int)

    data_tr_list = []
    data_te_list = []
    for v in view_list:
        data_tr_list.append(np.loadtxt(os.path.join(data_folder, f"{v}_tr.csv"), delimiter=','))
        data_te_list.append(np.loadtxt(os.path.join(data_folder, f"{v}_te.csv"), delimiter=','))

    X_tr = np.concatenate(data_tr_list, axis=1)
    X_te = np.concatenate(data_te_list, axis=1)

    return X_tr, X_te, labels_tr, labels_te


def get_classifiers():
    """Return dictionary of classifiers to evaluate."""
    clfs = {
        'SVM': SVC(kernel='rbf', probability=True, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    }
    if HAS_XGBOOST:
        clfs['XGBoost'] = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
    return clfs


def evaluate_classifier(clf, X_tr, X_te, y_tr, y_te):
    """Train and evaluate a classifier, return metrics dict."""
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_te_scaled = scaler.transform(X_te)

    clf.fit(X_tr_scaled, y_tr)
    y_pred = clf.predict(X_te_scaled)

    metrics = {
        'Accuracy': accuracy_score(y_te, y_pred),
        'F1': f1_score(y_te, y_pred),
    }

    if hasattr(clf, 'predict_proba'):
        y_prob = clf.predict_proba(X_te_scaled)[:, 1]
        metrics['AUC'] = roc_auc_score(y_te, y_prob)
    else:
        metrics['AUC'] = None

    return metrics


def run_single_view_classifiers(data_folder, view_list=[1, 2, 3]):
    """Run classifiers on each single view and all views combined."""
    view_names = {1: 'Species', 2: 'Enzyme', 3: 'Pathway'}
    results = {}

    labels_tr = np.loadtxt(os.path.join(data_folder, "labels_tr.csv"), delimiter=',').astype(int)
    labels_te = np.loadtxt(os.path.join(data_folder, "labels_te.csv"), delimiter=',').astype(int)

    configs = {}
    for v in view_list:
        X_tr = np.loadtxt(os.path.join(data_folder, f"{v}_tr.csv"), delimiter=',')
        X_te = np.loadtxt(os.path.join(data_folder, f"{v}_te.csv"), delimiter=',')
        configs[view_names[v]] = (X_tr, X_te)

    all_tr = np.concatenate([configs[view_names[v]][0] for v in view_list], axis=1)
    all_te = np.concatenate([configs[view_names[v]][1] for v in view_list], axis=1)
    configs['All Views'] = (all_tr, all_te)

    clfs = get_classifiers()

    for config_name, (X_tr, X_te) in configs.items():
        results[config_name] = {}
        for clf_name, clf in clfs.items():
            print(f"  {config_name} + {clf_name}...", end=" ", flush=True)
            try:
                metrics = evaluate_classifier(clf, X_tr, X_te, labels_tr, labels_te)
                results[config_name][clf_name] = metrics
                print(f"ACC={metrics['Accuracy']:.3f} F1={metrics['F1']:.3f} AUC={metrics['AUC']:.3f}")
            except Exception as e:
                print(f"ERROR: {e}")
                results[config_name][clf_name] = {'Accuracy': None, 'F1': None, 'AUC': None}

    return results


def main():
    datasets = {
        'CRC': 'CRC (Global)',
        'CRC_AUT': 'CRC (AUT)',
        'CRC_IND': 'CRC (IND)',
    }

    all_results = {}
    for folder, name in datasets.items():
        if not os.path.exists(folder):
            print(f"Skipping {name}: folder '{folder}' not found")
            continue
        print(f"\n{'='*60}")
        print(f"Dataset: {name}")
        print(f"{'='*60}")
        all_results[name] = run_single_view_classifiers(folder)

    os.makedirs("results", exist_ok=True)
    with open("results/classifier_comparison.json", 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to results/classifier_comparison.json")


if __name__ == "__main__":
    main()

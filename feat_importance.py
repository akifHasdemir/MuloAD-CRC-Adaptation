import os
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from utils import load_model_dict
from models import init_model_dict
from train_test import prepare_trte_data, gen_trte_adj_mat, test_epoch

cuda = True if torch.cuda.is_available() else False

DATASET_CONFIG = {
    "ROSMAP":   {"adj_parameter": 2,  "dim_he_list": [200, 200, 100]},
    "BRCA":     {"adj_parameter": 10, "dim_he_list": [400, 400, 200]},
    "RiMod_FTD": {"adj_parameter": 2,  "dim_he_list": [200, 200, 100]},
}
DEFAULT_CONFIG = {"adj_parameter": 2, "dim_he_list": [200, 200, 100]}


def _compute_f1(labels, predictions, num_class):
    average = "binary" if num_class == 2 else "macro"
    return f1_score(labels, predictions, average=average)


def _load_feature_names(data_folder, view_list):
    featname_list = []
    for v in view_list:
        path = os.path.join(data_folder, str(v) + "_featname.csv")
        df = pd.read_csv(path, header=None)
        featname_list.append(df.values.flatten())
    return featname_list


def _load_trained_model(model_folder, num_view, num_class, dim_list, dim_he_list, dim_hvcdn):
    model_dict = init_model_dict(num_view, num_class, dim_list, dim_he_list, dim_hvcdn)
    if cuda:
        for m in model_dict:
            model_dict[m].cuda()
    model_dict = load_model_dict(model_folder, model_dict)
    return model_dict


def _compute_single_feature_importance(
    view_idx, feat_idx, data_tr_list, data_trte_list, trte_idx,
    adj_parameter, model_dict, labels_te, num_class, baseline_f1, num_features
):
    feat_tr_backup = data_tr_list[view_idx][:, feat_idx].clone()
    feat_trte_backup = data_trte_list[view_idx][:, feat_idx].clone()

    data_tr_list[view_idx][:, feat_idx] = 0
    data_trte_list[view_idx][:, feat_idx] = 0

    _, adj_te_list = gen_trte_adj_mat(data_tr_list, data_trte_list, trte_idx, adj_parameter)
    te_prob = test_epoch(data_trte_list, adj_te_list, trte_idx["te"], model_dict)
    ablated_f1 = _compute_f1(labels_te, te_prob.argmax(1), num_class)

    data_tr_list[view_idx][:, feat_idx] = feat_tr_backup
    data_trte_list[view_idx][:, feat_idx] = feat_trte_backup

    return (baseline_f1 - ablated_f1) * num_features


def cal_feat_imp(data_folder, model_folder, view_list, num_class):
    num_view = len(view_list)
    dim_hvcdn = pow(num_class, num_view)
    config = DATASET_CONFIG.get(data_folder, DEFAULT_CONFIG)
    adj_parameter = config["adj_parameter"]
    dim_he_list = config["dim_he_list"]

    data_tr_list, data_trte_list, trte_idx, labels_trte = prepare_trte_data(data_folder, view_list)
    adj_tr_list, adj_te_list = gen_trte_adj_mat(data_tr_list, data_trte_list, trte_idx, adj_parameter)
    featname_list = _load_feature_names(data_folder, view_list)

    dim_list = [x.shape[1] for x in data_tr_list]
    model_dict = _load_trained_model(model_folder, num_view, num_class, dim_list, dim_he_list, dim_hvcdn)

    te_prob = test_epoch(data_trte_list, adj_te_list, trte_idx["te"], model_dict)
    labels_te = labels_trte[trte_idx["te"]]
    baseline_f1 = _compute_f1(labels_te, te_prob.argmax(1), num_class)

    feat_imp_list = []
    for v in range(len(featname_list)):
        importance_scores = np.zeros(dim_list[v])
        for j in range(dim_list[v]):
            importance_scores[j] = _compute_single_feature_importance(
                v, j, data_tr_list, data_trte_list, trte_idx,
                adj_parameter, model_dict, labels_te, num_class,
                baseline_f1, dim_list[v]
            )
        feat_imp_list.append(pd.DataFrame({
            "feat_name": featname_list[v],
            "imp": importance_scores,
        }))

    return feat_imp_list


def summarize_imp_feat(featimp_list_list, topn=30):
    all_frames = []
    for rep_idx, rep_featimp in enumerate(featimp_list_list):
        for view_idx, df_view in enumerate(rep_featimp):
            df = df_view.copy()
            df["omics"] = view_idx
            all_frames.append(df)

    df_all = pd.concat(all_frames, ignore_index=True)
    df_top = (
        df_all
        .groupby(["feat_name", "omics"])["imp"]
        .sum()
        .reset_index()
        .sort_values(by="imp", ascending=False)
        .iloc[:topn]
    )

    print("{:}\t{:}\t{:}".format("Rank", "Feature name", "Importance"))
    for rank, (_, row) in enumerate(df_top.iterrows(), start=1):
        print("{:}\t{:}\t{:}".format(rank, row["feat_name"], row["imp"]))

    return df_top

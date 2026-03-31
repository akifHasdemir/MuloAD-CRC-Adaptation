"""
Run MuloAD on CRC datasets: Global, AUT population, IND population.
Saves metrics to JSON for later table/figure generation.
"""
import os
import sys
import json
import random
import numpy as np
import torch
from train_test import train_test


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def run_dataset(data_folder, num_class=2, num_rep=5, base_seed=42):
    """Run MuloAD on a single dataset for num_rep replicates."""
    view_list = [1, 2, 3]
    num_epoch_pretrain = 500
    num_epoch = 2500
    lr_e_pretrain = 1e-3
    lr_e = 5e-4
    lr_c = 1e-3

    for rep in range(1, num_rep + 1):
        seed = base_seed + rep
        set_seed(seed)
        print(f"\n{'='*50}")
        print(f"[{data_folder}] Replicate {rep}/{num_rep} (seed={seed})")
        print(f"{'='*50}")
        save_folder = os.path.join(data_folder, "models", str(rep))
        train_test(data_folder, view_list, num_class,
                   lr_e_pretrain, lr_e, lr_c,
                   num_epoch_pretrain, num_epoch,
                   save_model_folder=save_folder)


if __name__ == "__main__":
    datasets = sys.argv[1:] if len(sys.argv) > 1 else ["CRC", "CRC_AUT", "CRC_IND"]

    for ds in datasets:
        if not os.path.exists(ds):
            print(f"WARNING: Dataset folder '{ds}' not found, skipping.")
            continue
        print(f"\n{'#'*60}")
        print(f"# Running MuloAD on: {ds}")
        print(f"{'#'*60}")
        run_dataset(ds)

""" Example for classification
"""
import os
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


if __name__ == "__main__":    
    data_folder = 'ROSMAP'
    view_list = [1,2,3]
    num_epoch_pretrain = 500
    num_epoch = 2500
    lr_e_pretrain = 1e-3
    lr_e = 5e-4
    lr_c = 1e-3
    num_rep = 5
    base_seed = 42
    
    if data_folder == 'ROSMAP':
        num_class = 2
    if data_folder == 'BRCA':
        num_class = 5
    
    for rep in range(1, num_rep + 1):
        seed = base_seed + rep
        set_seed(seed)
        print(f"\n{'='*50}")
        print(f"Replicate {rep}/{num_rep} (seed={seed})")
        print(f"{'='*50}")
        save_folder = os.path.join(data_folder, "models", str(rep))
        train_test(data_folder, view_list, num_class,
                   lr_e_pretrain, lr_e, lr_c, 
                   num_epoch_pretrain, num_epoch,
                   save_model_folder=save_folder)             

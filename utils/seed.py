import os
import random
import numpy as np
import torch


def set_random_seed(seed=42):
    """
    set all random seeds for reproducibility.
    """
    if seed is None:
        return

    # Python内置random模块
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用多GPU
    
    # 确保CUDA操作的确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # 设置环境变量（可选，用于某些情况下的完全确定性）
    os.environ['PYTHONHASHSEED'] = str(seed)

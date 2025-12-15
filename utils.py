import torch
import numpy as np
import random

def set_seed(seed):
    """
    设置随机种子以确保结果的可重复性。
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True  # 固定CUDA卷积算法
    torch.backends.cudnn.benchmark = False     # 关闭自动寻找最优卷积算法

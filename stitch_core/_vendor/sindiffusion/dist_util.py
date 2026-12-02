"""
单卡版 dist_util —— 去掉所有 MPI / torch.distributed 依赖。
"""

import io
import blobfile as bf
import torch as th


def setup_dist():
    """单卡无需初始化，保留空函数供调用方兼容。"""
    pass


def dev():
    """返回当前可用设备。"""
    if th.cuda.is_available():
        return th.device("cuda")
    return th.device("cpu")


def load_state_dict(path, **kwargs):
    """直接加载 PyTorch checkpoint，无 MPI 广播。"""
    with bf.BlobFile(path, "rb") as f:
        data = f.read()
    return th.load(io.BytesIO(data), **kwargs)


def sync_params(params):
    """单卡无需同步参数，保留空函数供调用方兼容。"""
    pass

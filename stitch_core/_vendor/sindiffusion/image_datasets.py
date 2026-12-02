# STITCH integration: explicit device/mask/worker inputs; numerical operations unchanged.
"""
单卡版 image_datasets —— 去掉所有 MPI 依赖，裁剪训练版本。

训练策略（use_crop=True）：
  从 mask 有效区域内随机裁剪 patch，再 resize 到 resolution，
  模型永远看不到洞。patch_size 由二分搜索自动从 mask 推算，
  无需手动指定，对任意洞形通用。

use_crop=False 时退回原有全图 + mask-weighted loss 行为。
"""

import math
import random
import os
from PIL import Image
import blobfile as bf
import numpy as np
import cv2
from torch.utils.data import DataLoader, Dataset


def load_data(
    *,
    data_dir,
    batch_size,
    image_size,
    class_cond=False,
    deterministic=False,
    random_crop=False,
    random_flip=True,
    scale_init=1.0,
    scale_factor=0.75,
    stop_scale=16,
    current_scale=0,
    use_crop=True,          # ← 新增：是否启用裁剪训练
    min_valid_ratio=0.95,   # ← 新增：patch 内有效像素最低比例
    mask_path=None,
    num_workers=1,
    size_step=32,           # ← 新增：patch_size 对齐步长（UNet 下采样要求）
):
    """
    返回 (images, kwargs) 的无限生成器。
    use_crop=True 时 kwargs 为空 dict（不含 mask）；
    use_crop=False 时 kwargs 可含 "mask"（退回旧行为）。
    """
    if not data_dir:
        raise ValueError("unspecified data directory")
    dataset = ImageDataset(
        image_size,
        data_dir,
        scale_init=scale_init,
        scale_factor=scale_factor,
        stop_scale=stop_scale,
        current_scale=current_scale,
        use_crop=use_crop,
        min_valid_ratio=min_valid_ratio,
        size_step=size_step,
        mask_path=mask_path,
    )
    if deterministic:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=True
        )
    else:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True
        )
    while True:
        yield from loader


def _list_image_files_recursively(data_dir):
    results = []
    for entry in sorted(bf.listdir(data_dir)):
        full_path = bf.join(data_dir, entry)
        ext = entry.split(".")[-1]
        if "." in entry and ext.lower() in ["jpg", "jpeg", "png", "gif"]:
            results.append(full_path)
        elif bf.isdir(full_path):
            results.extend(_list_image_files_recursively(full_path))
    return results


class ImageDataset(Dataset):
    def __init__(
        self,
        resolution,
        image_path,
        classes=None,
        shard=0,
        num_shards=1,
        scale_init=1.0,
        scale_factor=0.75,
        stop_scale=16,
        current_scale=0,
        blur_lr_image=True,
        use_crop=True,         # 是否启用裁剪训练
        min_valid_ratio=0.95,  # patch 内有效像素（mask=1）的最低比例
        mask_path=None,
        size_step=32,          # patch_size 必须是此值的倍数
    ):
        super().__init__()
        self.resolution = resolution
        self.use_crop = use_crop

        with bf.BlobFile(image_path, "rb") as f:
            pil_image = Image.open(f)
            pil_image.load()

        current_factor = scale_init * math.pow(scale_factor, stop_scale - current_scale)
        curr_w = round(pil_image.size[0] * current_factor)
        curr_h = round(pil_image.size[1] * current_factor)

        self.pil_image = pil_image.resize((curr_w, curr_h)).convert("RGB")

        # ── Mask 加载 ──
        mask_path = mask_path if mask_path is not None else image_path.replace("train_input.png", "sindiffusion_mask.png")
        if os.path.exists(mask_path):
            with bf.BlobFile(mask_path, "rb") as f:
                pil_mask = Image.open(f).convert("L")
            self.pil_mask = pil_mask.resize((curr_w, curr_h), resample=Image.NEAREST)
            self.mask_arr = np.array(self.pil_mask, dtype=np.float32) / 255.0  # H×W
        else:
            self.pil_mask = None
            self.mask_arr = None

        # ── 低分辨率条件图（多尺度用） ──
        if current_scale != 0:
            lr_scale = scale_init * math.pow(scale_factor, stop_scale - current_scale + 1)
            pil_image_lr = pil_image.resize(
                (round(pil_image.size[0] * lr_scale), round(pil_image.size[1] * lr_scale))
            )
            pil_image_lr = pil_image_lr.resize(
                (round(pil_image.size[0] * current_factor), round(pil_image.size[1] * current_factor))
            )
            self.pil_image_lr = pil_image_lr.convert("RGB")
        else:
            self.pil_image_lr = None

        self.blur_lr_image = blur_lr_image

        # ── 裁剪训练：自动推算最优 patch_size ──
        self.patch_size = None
        self._valid_origins = None   # None = 任意位置均合法（无 mask 时）

        if self.use_crop:
            if self.mask_arr is not None:
                best_size, valid_origins = self._find_max_patch_size(
                    self.mask_arr, min_valid_ratio, size_step
                )
                if best_size is None:
                    # 找不到合法 patch → 强制退回全图模式并给出警告
                    self.use_crop = False
                    print(
                        f"[WARNING] use_crop=True but no valid patch found "
                        f"(min_valid_ratio={min_valid_ratio}, image={curr_h}x{curr_w}). "
                        f"Falling back to full-image mode (mask-weighted loss)."
                    )
                else:
                    self.patch_size = best_size
                    self.resolution = best_size
                    self._valid_origins = valid_origins
                    print(
                        f"[INFO] Crop training enabled. "
                        f"patch_size={best_size}x{best_size}, "
                        f"{len(valid_origins)} valid origins, "
                        f"will be resized to {resolution}x{resolution}."
                    )
            else:
                # 无 mask：patch_size 取图短边，对齐到 size_step
                self.patch_size = (min(curr_h, curr_w) // size_step) * size_step
                self.patch_size = max(size_step, self.patch_size)
                print(
                    f"[INFO] Crop training enabled (no mask). "
                    f"patch_size={self.patch_size}x{self.patch_size}, "
                    f"will be resized to {resolution}x{resolution}."
                )
        else:
            print(
                "[INFO] Crop training disabled. Full-image mode"
                + (" with mask-weighted loss." if self.mask_arr is not None else ".")
            )

    # ──────────────────────────────────────────────
    # 积分图工具
    # ──────────────────────────────────────────────

    @staticmethod
    def _build_sat(mask: np.ndarray) -> np.ndarray:
        """构建二值化积分图（Summed Area Table）。"""
        binary = (mask > 0.5).astype(np.float64)
        return binary.cumsum(axis=0).cumsum(axis=1)

    @staticmethod
    def _query_sat(sat: np.ndarray, r: int, c: int, patch_size: int) -> float:
        """用积分图查询 [r, r+p) x [c, c+p) 内的有效像素数。"""
        r2, c2 = r + patch_size - 1, c + patch_size - 1
        s = sat[r2, c2]
        if r > 0:
            s -= sat[r - 1, c2]
        if c > 0:
            s -= sat[r2, c - 1]
        if r > 0 and c > 0:
            s += sat[r - 1, c - 1]
        return s

    @staticmethod
    def _precompute_valid_origins(
        mask: np.ndarray, patch_size: int, min_valid_ratio: float
    ):
        """
        用积分图在 O(H*W) 内找出所有满足
        '有效像素占比 >= min_valid_ratio' 的裁剪左上角坐标。
        """
        H, W = mask.shape
        if H < patch_size or W < patch_size:
            return []
        sat = ImageDataset._build_sat(mask)
        threshold = min_valid_ratio * patch_size * patch_size
        origins = []
        for r in range(H - patch_size + 1):
            for c in range(W - patch_size + 1):
                if ImageDataset._query_sat(sat, r, c, patch_size) >= threshold:
                    origins.append((r, c))
        return origins

    @staticmethod
    def _find_max_patch_size(
        mask: np.ndarray, min_valid_ratio: float, size_step: int = 32
    ):
        """
        二分搜索：找到最大的 patch_size（size_step 的倍数），
        使得图中至少存在一个满足 min_valid_ratio 的裁剪起点。

        返回 (best_patch_size, valid_origins)，找不到时返回 (None, [])。
        """
        H, W = mask.shape
        lo = size_step
        hi = (min(H, W) // size_step) * size_step

        if lo > hi:
            return None, []

        best_size = None
        best_origins = []

        while lo <= hi:
            mid = ((lo + hi) // 2 // size_step) * size_step
            origins = ImageDataset._precompute_valid_origins(mask, mid, min_valid_ratio)
            if len(origins) > 0:
                best_size = mid
                best_origins = origins
                lo = mid + size_step   # 可行，尝试更大
            else:
                hi = mid - size_step   # 不可行，缩小

        return best_size, best_origins

    # ──────────────────────────────────────────────
    # Dataset 接口
    # ──────────────────────────────────────────────

    def __len__(self):
        return 10000

    def __getitem__(self, idx):
        if self.use_crop:
            arr = np.array(self.pil_image, dtype=np.float32)

            if self._valid_origins is not None:
                # 有 mask：从预计算的合法起点中随机选一个
                r, c = random.choice(self._valid_origins)
            else:
                # 无 mask：完全随机选起点
                H, W = arr.shape[:2]
                r = random.randrange(H - self.patch_size + 1)
                c = random.randrange(W - self.patch_size + 1)

            # 直接切片，不 resize，保持物理尺度
            arr = arr[r:r + self.patch_size, c:c + self.patch_size]
            arr = arr.astype(np.float32) / 127.5 - 1
            return np.transpose(arr, [2, 0, 1]), {}

        else:
            # 全图模式（兼容旧行为，mask-weighted loss）
            arr = np.array(self.pil_image, dtype=np.float32)
            arr = arr.astype(np.float32) / 127.5 - 1
            out_dict = {}
            if self.mask_arr is not None:
                out_dict["mask"] = np.expand_dims(
                    self.mask_arr.astype(np.float32), axis=0
                )
            return np.transpose(arr, [2, 0, 1]), out_dict

# ──────────────────────────────────────────────
# 裁剪工具函数（原 SinDiffusion 实现，保持不变）
# ──────────────────────────────────────────────

def center_crop_arr(pil_image, image_size, crop_size):
    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - crop_size) // 2
    crop_x = (arr.shape[1] - crop_size) // 2
    arr = arr[crop_y : crop_y + crop_size, crop_x : crop_x + crop_size]
    arr = cv2.resize(arr, (image_size, image_size))
    return arr, (crop_y, crop_x)


def random_crop_arr(pil_image, image_size, crop_size, xy=None):
    arr = np.array(pil_image)
    crop_y = random.randrange(arr.shape[0] - crop_size + 1) if xy is None else xy[0]
    crop_x = random.randrange(arr.shape[1] - crop_size + 1) if xy is None else xy[1]
    arr = arr[crop_y : crop_y + crop_size, crop_x : crop_x + crop_size]
    arr = cv2.resize(arr, (image_size, image_size))
    return arr, (crop_y, crop_x)

import os
import random
import numpy as np
from PIL import Image
import torchvision.transforms as T
import torchvision.transforms.functional as F
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import torch
from torch.utils.data import ConcatDataset, random_split

def build_mixed_dataloader(datasets_exp, datasets_clinical, batch_size, num_workers, exp_sample_ratio=1.0, img_size=256, augment=False,crop= False):
    """
    构建混合 DataLoader：
      - 从实验数据集中按比例采样 exp_sample_ratio；
      - 临床数据集全量使用；
      - 两者直接拼接后随机打乱。
    同时返回训练和验证集 DataLoader。
    """
    # 训练集
    exp_dataset_full = HIFUDataset(datasets_exp, split="train", img_size=img_size, augment=augment,crop=crop)
    clinical_dataset = HIFUDataset(datasets_clinical, split="train", img_size=img_size, augment=augment, crop_white=False,crop=crop)

    if exp_sample_ratio < 1.0:
        exp_len = len(exp_dataset_full)
        sample_len = int(exp_len * exp_sample_ratio)
        exp_dataset, _ = random_split(exp_dataset_full, [sample_len, exp_len - sample_len])
    else:
        exp_dataset = exp_dataset_full

    combined_train = ConcatDataset([exp_dataset, clinical_dataset])

    train_loader = DataLoader(
        combined_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    # 验证集
    exp_val = HIFUDataset(datasets_exp, split="val", img_size=img_size, augment=False,crop=crop)
    clinical_val = HIFUDataset(datasets_clinical, split="val", img_size=img_size, augment=False, crop_white=False,crop=crop)

    if exp_sample_ratio < 1.0:
        exp_len_val = len(exp_val)
        sample_len_val = int(exp_len_val * exp_sample_ratio)
        exp_val, _ = random_split(exp_val, [sample_len_val, exp_len_val - sample_len_val])

    combined_val = ConcatDataset([exp_val, clinical_val])

    val_loader = DataLoader(
        combined_val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader




def crop_white_borders(img: Image.Image, white_thr: int = 250):
    """
    去掉四周接近白色(>= white_thr)的边框。
    Args:
        img: PIL.Image
        white_thr: 阈值，像素>=该值视为白色
    """
    arr = np.array(img.convert("L"))
    mask = arr < white_thr  # 内容区域为 True
    if not mask.any():
        return img  # 全白，返回原图

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]

    return img.crop((x_min, y_min, x_max + 1, y_max + 1))

class HIFUDataset(Dataset):
    """
    数据目录结构:
      root/
        train/
          input/   带干扰图
          label/   无干扰GT
        val/
          input/
          label/
        test/
          input/
          label/
    该数据集支持基于影像模式后缀(_DW, _LS, _WB)的分类，共3类。
    """

    modality_to_id = {"DW": 0, "LS": 1, "WB": 2}

    def __init__(self, root, split="train", img_size=256,crop_white = True, augment=True, crop = False):
        split_root = os.path.join(root, split)
        direct_root = root
        if os.path.isdir(os.path.join(split_root, "input")):
            self.root = split_root
        elif os.path.isdir(os.path.join(direct_root, "input")):
            self.root = direct_root
        else:
            self.root = split_root
        self.split = split
        self.img_size = img_size
        self.img_dir = os.path.join(self.root, "input")
        self.label_dir = os.path.join(self.root, "label")
        self.crop_white = crop_white
        self.augment = augment and (split == "train")  # 只对训练集做增强
        self.crop = crop

        # 筛选图像文件
        self.fnames = sorted([
            f for f in os.listdir(self.img_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
            and not f.startswith("._")
            and os.path.isfile(os.path.join(self.label_dir, f))
        ])

    def __len__(self):
        return len(self.fnames)

    def __getitem__(self, idx):
        fname = self.fnames[idx]
        x_path = os.path.join(self.img_dir, fname)
        y_path = os.path.join(self.label_dir, fname)

        x = Image.open(x_path).convert("L")
        y = Image.open(y_path).convert("L")

        # 去白边
        if self.crop_white:
            x = crop_white_borders(x)
            y = crop_white_borders(y)

        # 数据增强（只在 train split）
        if self.augment:
            # Spatial transforms applied identically to x and y
            # Rotation
            if random.random() < 0.5:
                angle = random.uniform(-10, 10)
                x = F.rotate(x, angle, fill=255)
                y = F.rotate(y, angle, fill=255)
            # Horizontal flip
            if random.random() < 0.5:
                x = F.hflip(x)
                y = F.hflip(y)
            # Vertical flip
            if random.random() < 0.3:
                x = F.vflip(x)
                y = F.vflip(y)
            # Intensity transforms applied only to x
            if random.random() < 0.3:
                brightness_factor = random.uniform(0.8, 1.2)
                x = F.adjust_brightness(x, brightness_factor)
            if random.random() < 0.3:
                contrast_factor = random.uniform(0.8, 1.2)
                x = F.adjust_contrast(x, contrast_factor)

        # resize + crop with identical region, then ToTensor/Normalize
        # Decompose base_transform to ensure identical crop for x and y
        resize = T.Resize((self.img_size, self.img_size), interpolation=T.InterpolationMode.BICUBIC)
        to_tensor = T.ToTensor()
        normalize = T.Normalize([0.5], [0.5])
        x = resize(x)
        y = resize(y)
        if self.crop:
            if self.split == "train":
                # Use RandomCrop with identical params for x and y
                i, j, h, w = T.RandomCrop.get_params(x, output_size=(128, 128))
                x = F.crop(x, i, j, h, w)
                y = F.crop(y, i, j, h, w)
            else:
                # Use CenterCrop (identical for both)
                x = F.center_crop(x, (128, 128))
                y = F.center_crop(y, (128, 128))
        x = to_tensor(x)
        y = to_tensor(y)
        x = normalize(x)
        y = normalize(y)

        # 提取图像模式后缀作为分类标签
        base_name = os.path.splitext(fname)[0]
        suffix = base_name.split('_')[-1]
        class_id = self.modality_to_id.get(suffix, self.modality_to_id["LS"])  # 若未找到，返回 LS 的 id

        return x, y, class_id


import os
import random
import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as F
from torch.utils.data import Dataset


class PairedNPYDataset(Dataset):
    def __init__(self, data_dir, crop=False, augment=False, split="train"):
        self.data_dir = os.path.join(data_dir, split)
        self.files = sorted([os.path.join(self.data_dir, f) for f in os.listdir(self.data_dir) if f.endswith('.npy')])
        if len(self.files) == 0:
            raise RuntimeError(f"No .npy files found in {self.data_dir}")
        self.crop = crop
        self.split = split
        self.augment = augment
        # [修正1] 移除了 self.normalize，因为输入已经是 [-1, 1]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        npy_path = self.files[idx]
        # shape [5, H, W]: lat_np, img_np, cond_np, cls_np, gt_np
        arr = np.load(npy_path)

        if arr.shape[0] != 5:
            raise RuntimeError(f"Expected first dimension 5 in {npy_path}, got {arr.shape[0]}")

        z = torch.from_numpy(arr[0]).float()  # Latent
        y = torch.from_numpy(arr[1]).float()  # Image / Pred
        cond = torch.from_numpy(arr[2]).float()  # Condition (HIFU)
        class_id = torch.from_numpy(arr[3]).long()  # Class ID
        label = torch.from_numpy(arr[4]).float()  # [修正2] 新增 Label (GT)

        # 1. Crop (裁剪) - 必须对所有 5 个张量做完全一样的裁剪
        if self.crop:
            if self.split == "train":  # training mode: Random Crop
                # 获取随机参数
                i, j, h, w = T.RandomCrop.get_params(z, output_size=(128, 128))
                # 应用相同的参数
                z = F.crop(z, i, j, h, w)
                cond = F.crop(cond, i, j, h, w)
                y = F.crop(y, i, j, h, w)
                class_id = F.crop(class_id, i, j, h, w)
                label = F.crop(label, i, j, h, w)  # [修正3] 同步裁剪
            else:  # validation/test mode: Center Crop
                z = F.center_crop(z, (128, 128))
                cond = F.center_crop(cond, (128, 128))
                y = F.center_crop(y, (128, 128))
                class_id = F.center_crop(class_id, (128, 128))
                label = F.center_crop(label, (128, 128))  # [修正3] 同步裁剪

        # 2. Data Augmentation (数据增强)
        if self.augment:
            # --- 几何变换 (必须同步应用到 label 和 class_id) ---

            # Rotation
            if random.random() < 0.5:
                angle = random.uniform(-10, 10)
                # [修正4] fill=-1.0 代表黑色背景 (因为数据范围是 -1 到 1)
                z = F.rotate(z, angle, fill=-1.0)
                cond = F.rotate(cond, angle, fill=-1.0)
                y = F.rotate(y, angle, fill=-1.0)
                # 注意：class_id 是 Long 类型，F.rotate 默认会用 Nearest 插值，这是对的
                class_id = F.rotate(class_id, angle, fill=0)
                # [修正3] 同步旋转 label
                label = F.rotate(label, angle, fill=-1.0)

            # Horizontal Flip
            if random.random() < 0.5:
                z = F.hflip(z)
                cond = F.hflip(cond)
                y = F.hflip(y)
                class_id = F.hflip(class_id)
                label = F.hflip(label)  # [修正3] 同步翻转

            # Vertical Flip
            if random.random() < 0.3:
                z = F.vflip(z)
                cond = F.vflip(cond)
                y = F.vflip(y)
                class_id = F.vflip(class_id)
                label = F.vflip(label)  # [修正3] 同步翻转

            # # --- 像素/强度变换 (仅应用于输入和 Latent，绝不要改变 Label/GT 的像素值) ---
            # if random.random() < 0.3:
            #     # 临时转到 [0, 1] 做增强
            #     cond_01 = (cond + 1) / 2
            #
            #     brightness_factor = random.uniform(0.8, 1.2)
            #     cond_01 = F.adjust_brightness(cond_01, brightness_factor)
            #
            #     # Z 保持原样！不要动它！
            #     # Label 保持原样！不要动它！
            #
            #     # 转回 [-1, 1]
            #     cond = (cond_01 * 2) - 1
            #     cond = cond.clamp(-1, 1)

        return z, cond, y, class_id, label

# ========== main 测试 ==========
if __name__ == "__main__":
    dataset = HIFUDataset("/path/to/DATA_ROOT", split="train", img_size=256)
    print(f"Train set size: {len(dataset)}")
    x, y, class_id = dataset[50]
    print("x:", x.shape, "y:", y.shape, "class_id:", class_id, "min/max:", x.min().item(), x.max().item())
    from torchvision.transforms.functional import to_pil_image
    # Convert normalized tensor back to image for saving
    x_img = to_pil_image(x * 0.5 + 0.5)
    y_img = to_pil_image(y * 0.5 + 0.5)
    x_img.save("debug_input.png")
    y_img.save("debug_label.png")

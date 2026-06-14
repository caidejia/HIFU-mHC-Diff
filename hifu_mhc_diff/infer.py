# supress_interference.py
# inference_teacher.py (updated for EDM reverse sampling)
import os, argparse, torch
import time
from pathlib import Path

from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm
from omegaconf import OmegaConf
import numpy as np

from hifu_mhc_diff.modeling_utils import encode_labels
from hifu_mhc_diff.dataset.dataset_HIFU import HIFUDataset
from hifu_mhc_diff.ssim import ssim, calculate_psnr,msssim  # adjust the path or module name accordingly
from piq import LPIPS
from hifu_mhc_diff.training.network_hifu_mhc import HIFUIntNetwork

# ---- EDM sampling utilities ----
def karras_sigmas(n, sigma_min, sigma_max, rho=7.0, device=None):
    # Karras schedule in EDM: interpolate in sigma^{1/rho}
    ramp = torch.linspace(0, 1, n, device=device)
    min_inv_rho = sigma_min ** (1.0 / rho)
    max_inv_rho = sigma_max ** (1.0 / rho)
    sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
    return sigmas

@torch.no_grad()
def edm_sample_ode(net, x_hifu,gaussian_noise, steps=40, sigma_min=0.002, sigma_max=80.0, rho=7.0, sampler='heun',visual=True, class_labels=None, S_churn=0.0, S_min=0.0, S_max=float("inf"), S_noise=1.0):

    device = x_hifu.device
    B, _, H, W = x_hifu.shape
    # Karras sigmas schedule
    sigmas = karras_sigmas(steps, sigma_min, sigma_max, rho=rho, device=device)
    # Start from Gaussian noise scaled by the first sigma in the schedule
    x = (gaussian_noise * sigmas[0]).to(torch.float64)

    for i in range(len(sigmas) - 1):
        sigma = sigmas[i]
        sigma_next = sigmas[i + 1]

        gamma = min(S_churn / steps, np.sqrt(2) - 1) if (S_min <= sigma <= S_max) else 0
        t_hat = sigma + gamma * sigma
        t_hat_in = t_hat.view(1, 1, 1, 1).expand(B, 1, 1, 1)
        x_hat = x + (t_hat**2 - sigma**2).sqrt() * S_noise * torch.randn_like(x)

        x0 = net(x_hifu, x_hat.float(), t_hat_in.float(), class_labels=class_labels).to(torch.float64)
        d_cur = (x_hat - x0) / t_hat
        x_next = x_hat + (sigma_next - t_hat) * d_cur

        if sampler == 'heun':
            x0_2 = net(x_hifu, x_next.float(), sigma_next.view(1, 1, 1, 1).expand(B, 1, 1, 1).float(), class_labels=class_labels).to(torch.float64)
            d_prime = (x_next - x0_2) / sigma_next
            x_next = x_hat + (sigma_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)

        if i % 5 == 0 and visual == True:  # 每5步显示一次，可根据需要调整
            import matplotlib.pyplot as plt
            plt.figure(figsize=(6, 2))

            plt.subplot(1, 3, 1)
            plt.imshow(((x_hat[0, 0].cpu().numpy() + 1) / 2), cmap='gray')
            plt.title(f'x_hat step {i}')
            plt.axis('off')

            plt.subplot(1, 3, 2)
            plt.imshow(((x0[0, 0].cpu().numpy() + 1) / 2), cmap='gray')
            plt.title('x0')
            plt.axis('off')

            plt.subplot(1, 3, 3)
            plt.imshow(((x_next[0, 0].cpu().numpy() + 1) / 2), cmap='gray')
            plt.title('x_next')
            plt.axis('off')

            plt.tight_layout()
            plt.show(block=False)
            plt.pause(0.3)
            plt.close()
        x = x_next

    return x.to(torch.float32).clamp(-1, 1)

# Helper to compute multiple image restoration metrics (can be extended with more metrics)
def compute_metrics(pred, target, device):
    # Ensure data in [0, 1] for these metrics
    pred_01 = (pred + 1) / 2
    target_01 = (target + 1) / 2
    # pred_01 = pred
    # target_01 = target
    # PSNR and MSE (Tensor-safe)
    mse_t = torch.mean((pred_01 - target_01) ** 2)
    mse_t = mse_t.clamp_min(1e-12)
    psnr_t = 10.0 * torch.log10(1.0 / mse_t)
    psnr = psnr_t.item()
    mse = mse_t.item()

    # SSIM
    ssim_val = ssim(pred_01, target_01).item()

    # MS-SSIM
    ms_ssim_val = msssim(pred_01, target_01, size_average=True).item()

    # LPIPS
    lpips_model = LPIPS().to(device)
    lpips_val = lpips_model(pred_01, target_01).mean().item()

    return {
        "mse": mse,
        "psnr": psnr,
        "ssim": ssim_val,
        "ms_ssim": ms_ssim_val,
        "lpips": lpips_val
    }


def save_array_as_pairs(
    output_dir: str,
    hifu_cond: torch.Tensor,
    pred: torch.Tensor,
    ground_truth: torch.Tensor,
    latents: torch.Tensor,
    class_id: torch.Tensor,
    save_start_idx: int,
):
    pred_np = pred.cpu().numpy()
    latents_np = latents.cpu().numpy()
    hifu_cond_np = hifu_cond.cpu().numpy()
    B, _, H, W = pred_np.shape
    class_id_np = class_id.cpu().numpy()
    class_id_np = class_id_np.reshape(B, 1, 1, 1)  # (B,1,1,1)
    class_id_np = np.tile(class_id_np, (1, 1, H, W))  # (B,1,H,W)
    ground_truth_np = ground_truth.cpu().numpy()
    instance_ids = list(range(save_start_idx, save_start_idx + len(pred_np)))
    output_dir = Path(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    # 遍历 batch 中的每个样本，逐个存储
    for iid, img_np, lat_np, cond_np, cls_np,gt_np in zip(
        instance_ids, pred_np, latents_np, hifu_cond_np, class_id_np,ground_truth_np
    ):
        pairs = np.stack([lat_np, img_np, cond_np, cls_np,gt_np], axis=0) #注意存储顺序
        np.save(os.path.join(output_dir, f"{iid:06d}.npy"), pairs)

def load_checkpoint(encoder, teacher, ckpt_path, ema=False):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    encoder.load_state_dict(ckpt["encoder"], strict=True)
    if ema and "ema" in ckpt:
        print("Loading EMA weights for teacher...")
        teacher.load_state_dict(ckpt["ema"], strict=False)
    else:
        teacher.load_state_dict(ckpt["teacher"], strict=True)
    return encoder, teacher

# ==========================================
# 修改点: inference 函数增加 split 参数
# ==========================================
import csv

def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")

@torch.no_grad()
def inference(
        data_root,
        ckpt_path,
        cfg,
        out_dir="results_teacher",
        batch_size=8,
        img_size=256,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        use_ema=True,
        steps=70,
        sampler='heun',
        sigma_min=0.002,
        sigma_max=80.0,
        crop_predict=False,
        save_pairs=False,
        save_path_pairs=None,
        global_save_idx=0,
        repeat_idx=0,
        visual=True,
        split="test"
):
    os.makedirs(out_dir, exist_ok=True)

    # --- 1. 恢复原始的变量定义 ---
    total_mse = 0.0
    total_ssim = 0.0
    total_psnr = 0.0
    total_ms_ssim = 0.0
    total_lpips = 0.0
    total_samples = 0

    print(f"Loading dataset split: {split}")

    # === Dataset ===
    # 强制 crop=True 以对齐训练时的频率特征
    test_set = HIFUDataset(data_root, split=split, img_size=img_size, augment=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=4)

    # === Models ===
    net = HIFUIntNetwork(
        encoder_cfg=cfg.encoder,
        teacher_cfg=cfg.teacher,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    if use_ema and "ema" in ckpt:
        print("Loading EMA weights for network...")
        net.load_state_dict(ckpt["net"], strict=True)
        net.load_state_dict(ckpt["ema"], strict=False)
    else:
        net.load_state_dict(ckpt["net"], strict=True)

    net.eval()

    # === 2. 初始化 CSV Writer ===
    # 文件名: {split}_metrics_rp{repeat_idx}.csv
    csv_path = os.path.join(out_dir, f"{split}_metrics_rp{repeat_idx}.csv")
    csv_file = open(csv_path, mode='w', newline='', encoding='utf-8')
    csv_writer = csv.writer(csv_file)
    # 写入表头
    csv_writer.writerow(["Index", "Filename", "PSNR", "SSIM", "MSE", "MS-SSIM", "LPIPS"])

    if save_pairs and save_path_pairs:
        save_path_pairs = os.path.join(save_path_pairs, split)
        os.makedirs(save_path_pairs, exist_ok=True)

    # === Run inference ===
    for idx, batch in enumerate(tqdm(test_loader, desc=f"Inference on {split}")):
        x_hifu, x_clean, class_labels_ = batch
        x_hifu = x_hifu.to(device).float()
        x_clean = x_clean.to(device).float()
        class_labels_ = class_labels_.to(device)

        if class_labels_ is not None:
            class_labels = encode_labels(class_labels_, label_dim=cfg.teacher.label_dim).float()

        B, _, H, W = x_hifu.shape
        gaussian_noise = torch.randn(B, 1, H, W, device=device)

        # --- 预测逻辑 ---
        if crop_predict:
            h_splits = torch.split(x_hifu, H // 2, dim=2)
            w_splits = [torch.split(hs, W // 2, dim=3) for hs in h_splits]
            patches = [ws for hs in w_splits for ws in hs]
            h_splits_noise = torch.split(gaussian_noise, H // 2, dim=2)
            w_splits_noise = [torch.split(hs, W // 2, dim=3) for hs in h_splits_noise]
            noise_patches = [ws for hs in w_splits_noise for ws in hs]

            pred_patches = []
            for p, g in zip(patches, noise_patches):
                pred_patch = edm_sample_ode(
                    net, p, g, steps=steps,
                    sigma_min=sigma_min, sigma_max=sigma_max,
                    sampler=sampler, class_labels=class_labels, visual=visual
                )
                pred_patches.append(pred_patch)
            pred_top = torch.cat(pred_patches[0:2], dim=3)
            pred_bottom = torch.cat(pred_patches[2:4], dim=3)
            pred = torch.cat([pred_top, pred_bottom], dim=2)
        else:
            pred = edm_sample_ode(
                net, x_hifu, gaussian_noise, steps=steps,
                sigma_min=sigma_min, sigma_max=sigma_max,
                sampler=sampler, class_labels=class_labels, visual=visual
            )
        pred = pred.clamp(-1, 1)

        # --- 3. 逐张处理：生成文件名 -> 计算单张指标 -> 写入CSV -> 累加总分 ---
        for b in range(B):
            current_idx = idx * batch_size + b

            # 生成独立文件名
            save_filename = f"{split}_rp{repeat_idx}_img{current_idx:06d}.png"

            if x_clean is not None:
                # 取出单张图进行计算 [1, C, H, W]
                single_pred = pred[b:b + 1]
                single_clean = x_clean[b:b + 1]

                metrics = compute_metrics(single_pred, single_clean, device)

                # 写入 CSV
                csv_writer.writerow([
                    current_idx,
                    save_filename,
                    f"{metrics['psnr']:.4f}",
                    f"{metrics['ssim']:.4f}",
                    f"{metrics['mse']:.6f}",
                    f"{metrics['ms_ssim']:.4f}",
                    f"{metrics['lpips']:.4f}"
                ])

                # 累加到总分变量 (恢复原始逻辑)
                total_mse += metrics["mse"]
                total_ssim += metrics["ssim"]
                total_psnr += metrics["psnr"]
                total_ms_ssim += metrics["ms_ssim"]
                total_lpips += metrics["lpips"]
                total_samples += 1

            # 保存图像
            if x_clean is not None:
                sample_grid = torch.stack([x_hifu[b], x_clean[b], pred[b]], dim=0)
            else:
                sample_grid = torch.stack([x_hifu[b], pred[b]], dim=0)

            save_path = os.path.join(out_dir, save_filename)
            save_image((sample_grid + 1) / 2, save_path, nrow=sample_grid.size(0), padding=0)

        # 保存 Numpy Pairs (Batch 级别处理)
        if save_pairs and save_path_pairs is not None:
            save_array_as_pairs(output_dir=save_path_pairs, hifu_cond=x_hifu, pred=pred, latents=gaussian_noise,
                                ground_truth=x_clean, class_id=class_labels_, save_start_idx=global_save_idx)
            global_save_idx += len(pred)

    csv_file.close()

    # --- 4. 计算平均值并保存 Summary ---
    if total_samples > 0:
        avg_mse = total_mse / total_samples
        avg_ssim = total_ssim / total_samples
        avg_psnr = total_psnr / total_samples
        avg_ms_ssim = total_ms_ssim / total_samples
        avg_lpips = total_lpips / total_samples

        stats_path = os.path.join(out_dir, f"rp{repeat_idx}_metrics.txt")
        with open(stats_path, "a") as f:
            f.write(
                f"\nDataset Split: {split}\n"
                f"Average MSE={avg_mse:.6f}, "
                f"Average SSIM={avg_ssim:.4f}, "
                f"Average PSNR={avg_psnr:.4f}, "
                f"Average MS-SSIM={avg_ms_ssim:.4f}, "
                f"Average LPIPS={avg_lpips:.4f}\n"
            )
        print(f"Metrics saved to {stats_path}")

    print(f"Inference finished for {split}, results saved to {out_dir}")
    return global_save_idx

# ==========================================
# 修改点: inference_onestep 函数增加 split 参数
# ==========================================
@torch.no_grad()
def inference_onestep(
        data_root,
        ckpt_path,
        cfg,
        out_dir="results_onestep",
        batch_size=8,
        img_size=256,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        use_ema=True,
        crop_predict=False,  # One-step 也可以支持 crop predict
        save_pairs=False,
        save_path_pairs=None,
        global_save_idx=0,
        repeat_idx=0,
        visual=True,
        split="test",
        # One-step 特有参数: 指定推理时的噪声强度 (通常是训练时的 max sigma)
        sigma_inference=80.0
):
    os.makedirs(out_dir, exist_ok=True)
    total_mse = 0.0
    total_ssim = 0.0
    total_psnr = 0.0
    total_ms_ssim = 0.0
    total_lpips = 0.0
    total_samples = 0
    # --- 1. 初始化指标累加器 ---
    total_metrics = {
        "mse": 0.0, "ssim": 0.0, "psnr": 0.0, "ms_ssim": 0.0, "lpips": 0.0
    }
    total_samples = 0

    print(f"Loading dataset split: {split} for One-Step Inference")

    # === Dataset ===
    # 强制 crop=True 对齐训练分布
    test_set = HIFUDataset(data_root, split=split, img_size=img_size, augment=False, crop=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=4)

    # === Models ===
    # 使用 HIFUIntNetwork 统一加载 (即使是 One-Step 模型，结构上也是 Encoder + Generator)
    net = HIFUIntNetwork(
        encoder_cfg=cfg.encoder,
        teacher_cfg=cfg.teacher,
    ).to(device)

    # === Load Checkpoint (与 inference 逻辑保持一致) ===
    ckpt = torch.load(ckpt_path, map_location="cpu")

    # 尝试检测是否为 One-Step 特有的 generator_state_dict 格式
    # 如果是，我们需要手动映射到 HIFUIntNetwork 的 teacher 部分，或者假设用户已经存成了 net 格式
    if "net" in ckpt:
        print("Loading standard 'net' weights...")
        net.load_state_dict(ckpt["net"], strict=True)
        if use_ema and "ema" in ckpt:
            print(">> Loading EMA weights...")
            net.load_state_dict(ckpt["ema"], strict=False)
    elif "generator_state_dict" in ckpt:
        # 兼容 04_train_onestep.py 保存的 best_student.pt 格式
        print("Loading One-Step 'generator_state_dict' format...")
        net.encoder.load_state_dict(ckpt["encoder"], strict=True)
        net.teacher.load_state_dict(ckpt["generator_state_dict"], strict=True)
        # One-step 训练通常没有额外的 EMA 键，或者已经融合
    else:
        # 最后的尝试：假设 ckpt 就是 state_dict
        try:
            net.load_state_dict(ckpt, strict=True)
        except:
            print("[Warning] Could not match strict keys. Trying loose load...")
            net.load_state_dict(ckpt, strict=False)

    net.eval()

    # === 初始化 CSV Writer ===
    csv_path = os.path.join(out_dir, f"{split}_onestep_metrics_rp{repeat_idx}.csv")
    csv_file = open(csv_path, mode='w', newline='', encoding='utf-8')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["Index", "Filename", "PSNR", "SSIM", "MSE", "MS-SSIM", "LPIPS"])

    if save_pairs and save_path_pairs:
        save_path_pairs = os.path.join(save_path_pairs, split)
        os.makedirs(save_path_pairs, exist_ok=True)

    # === Run inference ===
    for idx, batch in enumerate(tqdm(test_loader, desc=f"OneStep on {split}")):
        x_hifu, x_clean, class_labels_ = batch
        x_hifu = x_hifu.to(device).float()
        x_clean = x_clean.to(device).float()
        class_labels_ = class_labels_.to(device)

        if class_labels_ is not None:
            class_labels = encode_labels(class_labels_, label_dim=cfg.teacher.label_dim).float()

        B, _, H, W = x_hifu.shape
        gaussian_noise = torch.randn(B, 1, H, W, device=device)

        # 构造 Sigma 输入 (One-Step 通常使用固定的 sigma)
        sigma = torch.full((B,), sigma_inference, device=device)

        # --- 预测逻辑 (One-Step 直接前向传播，不循环) ---
        if crop_predict:
            # 切分逻辑
            h_splits = torch.split(x_hifu, H // 2, dim=2)
            w_splits = [torch.split(hs, W // 2, dim=3) for hs in h_splits]
            patches = [ws for hs in w_splits for ws in hs]

            h_splits_noise = torch.split(gaussian_noise, H // 2, dim=2)
            w_splits_noise = [torch.split(hs, W // 2, dim=3) for hs in h_splits_noise]
            noise_patches = [ws for hs in w_splits_noise for ws in hs]

            pred_patches = []
            for p, g in zip(patches, noise_patches):
                # 1. Encode
                cond_feat = net.encoder(p)
                # 2. Concat
                inp = torch.cat([g, cond_feat], dim=1)
                # 3. Predict (One-Step)
                # 注意：net.teacher 是 EDMPrecond，forward 需要 (x, sigma, labels)
                pred_p = net.teacher(inp, sigma, class_labels)
                pred_patches.append(pred_p)

            pred_top = torch.cat(pred_patches[0:2], dim=3)
            pred_bottom = torch.cat(pred_patches[2:4], dim=3)
            pred = torch.cat([pred_top, pred_bottom], dim=2)
        else:
            # 正常全图预测
            cond_feat = net.encoder(x_hifu)
            inp = torch.cat([gaussian_noise, cond_feat], dim=1)
            pred = net.teacher(inp, sigma, class_labels)

        pred = pred.clamp(-1, 1)

        # --- 逐张处理：文件名 -> 计算 -> CSV -> 保存 ---
        for b in range(B):
            current_idx = idx * batch_size + b

            # 生成独立文件名
            save_filename = f"{split}_rp{repeat_idx}_img{current_idx:06d}.png"

            if x_clean is not None:
                single_pred = pred[b:b + 1]
                single_clean = x_clean[b:b + 1]

                metrics = compute_metrics(single_pred, single_clean, device)

                # 写入 CSV
                csv_writer.writerow([
                    current_idx,
                    save_filename,
                    f"{metrics['psnr']:.4f}",
                    f"{metrics['ssim']:.4f}",
                    f"{metrics['mse']:.6f}",
                    f"{metrics['ms_ssim']:.4f}",
                    f"{metrics['lpips']:.4f}"
                ])

                # 累加总分
                total_mse += metrics["mse"]
                total_ssim += metrics["ssim"]
                total_psnr += metrics["psnr"]
                total_ms_ssim += metrics["ms_ssim"]
                total_lpips += metrics["lpips"]
                total_samples += 1

            # 保存图像
            if x_clean is not None:
                sample_grid = torch.stack([x_hifu[b], x_clean[b], pred[b]], dim=0)
            else:
                sample_grid = torch.stack([x_hifu[b], pred[b]], dim=0)

            save_path = os.path.join(out_dir, save_filename)
            save_image((sample_grid + 1) / 2, save_path, nrow=sample_grid.size(0), padding=0)

        # 保存 Numpy Pairs
        if save_pairs and save_path_pairs is not None:
            save_array_as_pairs(output_dir=save_path_pairs, hifu_cond=x_hifu, pred=pred, latents=gaussian_noise,
                                ground_truth=x_clean, class_id=class_labels_, save_start_idx=global_save_idx)
            global_save_idx += len(pred)

    csv_file.close()

    # === Summary ===
    if total_samples > 0:
        avg_mse = total_mse / total_samples
        avg_ssim = total_ssim / total_samples
        avg_psnr = total_psnr / total_samples
        avg_ms_ssim = total_ms_ssim / total_samples
        avg_lpips = total_lpips / total_samples

        stats_path = os.path.join(out_dir, f"rp{repeat_idx}_onestep_metrics.txt")
        with open(stats_path, "a") as f:
            f.write(
                f"\nDataset Split: {split}\n"
                f"Average MSE={avg_mse:.6f}, "
                f"Average SSIM={avg_ssim:.4f}, "
                f"Average PSNR={avg_psnr:.4f}, "
                f"Average MS-SSIM={avg_ms_ssim:.4f}, "
                f"Average LPIPS={avg_lpips:.4f}\n"
            )
        print(f"Metrics saved to {stats_path}")

    print(f"One-step inference finished, results saved to {out_dir}")
    return global_save_idx


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="/path/to/DATA_ROOT", help="Dataset root with train/val/test splits")
    parser.add_argument("--ckpt", type=str, default="checkpoints/student_mhc/best_student.pt", help="Path to trained checkpoint")
    parser.add_argument("--config", type=str, default="hifu_mhc_diff/config/student_mhc_release.yaml")
    parser.add_argument("--out_dir", type=str, default="outputs/mhc_onestep")
    parser.add_argument("--out_dir_pairs", type=str, default="outputs/pairs_mhc_onestep")
    parser.add_argument("--use_onestep", type=str2bool, default=True)
    parser.add_argument("--crop_predict", type=str2bool, default=False)
    parser.add_argument("--visual", type=str2bool, default=False)
    parser.add_argument("--save_pairs", type=str2bool, default=False)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--repeats_amount", type=int, default=1)
    parser.add_argument("--sampler", type=str, default="heun", choices=["heun", "euler"])
    parser.add_argument("--sigma_min", type=float, default=0.002)
    parser.add_argument("--sigma_max", type=float, default=80.0)
    parser.add_argument("--gpus", type=str, default="0", help="GPU ids to use, e.g. '2' or '2,3'")
    parser.add_argument("--split", type=str, default="test", choices=["train", "test", "val"],
                        help="Which dataset split to use for inference")
    args = parser.parse_args()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    # 更新输出目录，包含 split 名称
    args.out_dir = f"{args.out_dir}_{timestamp}_{args.split}"

    # Convert GPU string to a cleaned, comma-separated string of int ids
    gpu_ids = [int(x) for x in args.gpus.split(",")]
    device = torch.device(f"cuda:{gpu_ids[0]}" if torch.cuda.is_available() else "cpu")
    print(f"Using single GPU: {args.gpus}")

    cfg_full = OmegaConf.load(args.config)
    cfg = OmegaConf.create({
        "encoder": cfg_full.encoder,
        "teacher": cfg_full.teacher,
        "pretrained_path":cfg_full.pretrained_path
    })
    global_save_idx = 0
    for i in range(args.repeats_amount):
        print(f"Repeat {i+1} beginning:")
        if not args.use_onestep:
            global_save_idx = inference(
                data_root=args.data_root,
                ckpt_path=args.ckpt,
                cfg=cfg,
                batch_size=args.batch,
                out_dir=args.out_dir,
                device=device,
                steps=args.steps,
                sampler=args.sampler,
                sigma_min=args.sigma_min,
                sigma_max=args.sigma_max,
                crop_predict=args.crop_predict,
                save_pairs=args.save_pairs,
                save_path_pairs=args.out_dir_pairs,
                global_save_idx=global_save_idx,
                repeat_idx = i,
                visual = args.visual,
                split = args.split  # <--- 传递 split 参数
            )
        else:
            inference_onestep(
                data_root=args.data_root,
                ckpt_path=args.ckpt,
                cfg=cfg,
                batch_size=args.batch,
                out_dir=args.out_dir,
                device=device,
                use_ema=True,
                split = args.split  # <--- 传递 split 参数
            )
            break

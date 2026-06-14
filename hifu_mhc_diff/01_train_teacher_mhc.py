import os, math, argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
try:
    import wandb
except Exception:
    wandb = None
from omegaconf import OmegaConf
import shutil
import time
from hifu_mhc_diff.modeling_utils import  encode_labels
from hifu_mhc_diff.infer import edm_sample_ode
# === 导入你的模块 ===
from hifu_mhc_diff.training.network_hifu_mhc import HIFUIntNetwork
from hifu_mhc_diff.dataset.dataset_HIFU import HIFUDataset, build_mixed_dataloader  # 你需要实现的数据集
from hifu_mhc_diff.ssim import ssim, calculate_psnr

try:
    from piq import LPIPS
    has_lpips = True
except:
    has_lpips = False


def wandb_log(data):
    if wandb is not None:
        wandb.log(data)


# ======================
# 辅助工具
# ======================
class EMA:
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {}
        self.register(model)

    def register(self, model):
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[n] = p.data.clone()

    def update(self, model):
        # Safety Check: Do not update EMA if model weights are corrupted
        for p in model.parameters():
            if p.requires_grad:
                if torch.isnan(p).any() or torch.isinf(p).any():
                    print("[EMA] Warning: Model weights contain NaN/Inf. Skipping EMA update.")
                    return

        for n, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[n] = self.decay * self.shadow[n] + (1 - self.decay) * p.data

    def copy_to(self, model):
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.shadow:
                p.data.copy_(self.shadow[n])


def log_uniform_sigma(b, device, sigma_min=0.002, sigma_max=80.0):
    u = torch.rand(b, device=device)
    log_sigma = (1 - u) * math.log(sigma_max) + u * math.log(sigma_min)
    return torch.exp(log_sigma).view(-1, 1, 1, 1)


@torch.no_grad()
def _log_uniform_sigma(n, device, sigma_lo: float, sigma_hi: float):
    """在 [sigma_lo, sigma_hi] 上按对数均匀采样 n 个 sigma，返回形状 [n,1,1,1]."""
    # 采样 u ~ Uniform(0,1)，在 log 空间线性插值
    u = torch.rand(n, device=device)
    log_lo, log_hi = math.log(sigma_lo), math.log(sigma_hi)
    sig = torch.exp(u * (log_hi - log_lo) + log_lo)
    return sig.view(-1, 1, 1, 1)

@torch.no_grad()
def sample_sigma_mixture(
    B: int,
    device,
    low_range=(0.5, 20.0),     # 小/中噪声段
    high_range=(20.0, 80.0),   # 大噪声段；若训练把上限降到 35-40，则改为 (20.0, 40.0)
    p_low: float = 0.85,       # 小/中噪声占比：0.80~0.90 任选
):
    """
    采样混合噪声 sigma（log-uniform 两段混合）。
    返回形状 [B,1,1,1]，可直接喂给 EDM 前向。
    """
    assert 0.0 < p_low < 1.0, "p_low 应在 (0,1)"
    assert low_range[0] > 0 and high_range[0] > 0
    assert low_range[0] < low_range[1] and high_range[0] < high_range[1]

    # 随机决定每个样本来自哪一段
    choose_low = torch.rand(B, device=device) < p_low
    n_low = int(choose_low.sum().item())
    n_high = B - n_low

    sig = torch.empty(B, 1, 1, 1, device=device)

    if n_low > 0:
        sig[choose_low] = _log_uniform_sigma(
            n_low, device, sigma_lo=low_range[0], sigma_hi=low_range[1]
        )
    if n_high > 0:
        sig[~choose_low] = _log_uniform_sigma(
            n_high, device, sigma_lo=high_range[0], sigma_hi=high_range[1]
        )
    return sig

# ======================
# 训练函数
# ======================
def train(
    datasets,
    out_dir="runs_teacher",
    img_size=256,
    batch_size=8,
    epochs=100,
    num_workers=8,
    lr=2e-4,
    weight_decay=1e-4,
    sigma_data=0.5,
    use_lpips=True,
    amp=True,
    load_pretrained=False,
    pretrained_path=None,
    device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
    project="HIFU-EDM",
    run_name="teacher-train",
    encoder_cfg=None,
    teacher_cfg=None,
    mixture_sigma=False,
    sigma_min=0.002,
    sigma_max=80
):
    # === wandb init ===
    if wandb is not None:
        wandb.init(project=project, name=f"{run_name}_{timestamp}", config={
            "img_size": img_size,
            "batch_size": batch_size,
            "epochs": epochs,
            "lr": lr,
            "weight_decay": weight_decay,
            "sigma_data": sigma_data,
            "datasets": datasets
        })

    # === Dataset ===
    if not datasets.mix_train:
        train_set = HIFUDataset(datasets.exp, split="train", img_size=img_size,augment=False,crop= datasets.crop)
        val_set   = HIFUDataset(datasets.exp, split="val", img_size=img_size, augment=False, crop= datasets.crop)
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=True, drop_last=True)
        val_loader   = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                                  num_workers=num_workers, pin_memory=True, drop_last=False)
    else:
        if datasets.exp is not None and datasets.clinical is not None:
            train_loader,val_loader = build_mixed_dataloader(datasets.exp, datasets.clinical, batch_size, num_workers,
                                                  exp_sample_ratio=datasets.exp_sample_ratio, img_size=img_size,
                                                  augment=datasets.augment,crop= datasets.crop)
        else:
            raise ValueError("Both datasets_exp and datasets_clinical must be provided for training.")

    # === Models ===
    net = HIFUIntNetwork(
        encoder_cfg=encoder_cfg,
        teacher_cfg=teacher_cfg,
    ).to(device)

    optim = torch.optim.AdamW(
        net.parameters(),
        lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs, eta_min=1e-6)
    if load_pretrained and pretrained_path is not None:
        print("=> using pre-trained model '{}'".format(pretrained_path))
        checkpoint = torch.load(pretrained_path, map_location=device)
        if "net" in checkpoint:
            net.load_state_dict(checkpoint["net"])
        elif "encoder" in checkpoint and "teacher" in checkpoint:
            # backward compatibility: load separately if net not saved as a whole
            net.encoder.load_state_dict(checkpoint["encoder"])
            net.teacher.load_state_dict(checkpoint["teacher"])
        if "ema" in checkpoint:
            print("Loading EMA weights for generator...")
            net.teacher.load_state_dict(checkpoint["ema"], strict=False)

    ema = EMA(net, decay=0.9999)

    if use_lpips and has_lpips:
        lpips = LPIPS().to(device)
    else:
        lpips = None

    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    step = 0
    best_metric = 0

    for epoch in range(1, epochs + 1):
        net.train()

        pbar = tqdm(train_loader, total=len(train_loader), desc=f"Epoch {epoch}")

        for x_hifu, x_clean, class_id in pbar:
            step += 1
            x_hifu = x_hifu.to(device).float()
            x_clean = x_clean.to(device).float()
            class_id = class_id.to(device).long()
            class_id = encode_labels(class_id, label_dim=teacher_cfg.label_dim)
            B = x_clean.size(0)
            if mixture_sigma:
                sigma = sample_sigma_mixture(
                    B=batch_size,
                    device=device,
                    low_range=(0.5, 20.0),
                    high_range=(20.0, 80.0),
                    p_low=0.85,
                ).float()
            else:
                sigma = log_uniform_sigma(B, device=device,sigma_min=sigma_min,sigma_max=sigma_max).float() # (-1, 1, 1, 1) 控制噪声强度
            eps = torch.randn_like(x_clean).float()
            x_t = x_clean + sigma * eps

            if torch.isnan(x_hifu).any() or torch.isnan(x_clean).any():
                print(f"[Error] Step {step}: Input data contains NaNs! Skipping batch.")
                continue

            with torch.cuda.amp.autocast(enabled=amp):
                pred_x0 = net(x_hifu, x_t, sigma, class_labels=class_id)
                # Fix AMP Overflow: Calculate weight in Float32 (1/sigma^2 goes > 65504 for sigma < 0.004)
                sigma_f32 = sigma.float()
                w = 1.0 / (sigma_f32 ** 2) + 1.0 / (sigma_data ** 2)
                w = torch.clamp(w, max=1000.0)
                loss_edm = (w * (pred_x0.float() - x_clean.float()) ** 2).mean()
                if lpips is not None:
                    # Clamp prediction for LPIPS to prevent explosion in VGG / infinite gradients
                    pred_clamped = torch.clamp(pred_x0, -2.0, 2.0)
                    loss_perc = lpips((pred_clamped + 1) / 2, (x_clean + 1) / 2)
                    loss = loss_edm + 0.25 * loss_perc
                else:
                    loss = loss_edm
            
            # === NaN Guard: Skip Step if Loss is Invalid ===
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"[Warning] Step {step}: Loss is {loss.item()}. Skipping update to protect weights.")
                wandb_log({"train/loss_nan_inf": 1, "step": step}) # Log the event
                optim.zero_grad(set_to_none=True)
                continue

            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            
            # Check for bad gradients after unscaling
            grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                 print(f"[Warning] Step {step}: Gradient norm is {grad_norm}. Scaler will skip optimizer step and reduce scale.")
                 wandb_log({"train/grad_nan_inf": 1, "step": step}) 
                 # Do not continue; let scaler.step/update handle the backoff.

            scaler.step(optim)
            scaler.update()

            ema.update(net)

            # === Periodic Model Health Check ===
            if step % 100 == 0:
                has_nan = False
                for name, param in net.named_parameters():
                     if torch.isnan(param).any() or torch.isinf(param).any():
                         print(f"[Critical] Step {step}: Parameter {name} contains NaNs! Stopping training.")
                         has_nan = True
                         break
                if has_nan:
                    wandb_log({"train/model_died": 1, "step": step})
                    # Optional: save crash checkpoint
                    torch.save(net.state_dict(), os.path.join(out_dir, f"ckpt_crash_step{step}.pt"))
                    raise RuntimeError(f"Model Training Collapsed at step {step}")

            # 🔹 wandb logging
            if lpips is not None:
                wandb_log({
                    "train/loss": loss.item(),
                    "train/loss_edm": loss_edm.item(),
                    "train/loss_lpips": float(loss_perc),
                    "step": step
                })
            else:
                wandb_log({
                    "train/loss": loss.item(),
                    "train/loss_edm": loss_edm.item(),
                    "step": step
                })
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # === Validation ===
        net.eval()
        val_loss = 0.0
        total_psnr = 0.0
        total_ssim = 0.0
        with torch.no_grad():
            pbar_val = tqdm(val_loader, total=len(val_loader), desc=f"Validation {epoch}")
            i = 0
            total_batches = len(val_loader)
            sample_indices = set(int(j * total_batches / 10) for j in range(10))
            sample_indices.add(total_batches - 1)
            for x_hifu, x_clean, class_id in pbar_val:
                x_hifu = x_hifu.to(device).float()
                x_clean = x_clean.to(device).float()
                
                # Check val data
                if torch.isnan(x_hifu).any() or torch.isnan(x_clean).any():
                    continue

                class_id = class_id.to(device)
                B, _, H, W = x_clean.shape
                sigma = log_uniform_sigma(B, device=device,sigma_min=sigma_min,sigma_max=sigma_max)
                x_t = x_clean + sigma * torch.randn_like(x_clean)
                class_id = encode_labels(class_id, label_dim=teacher_cfg.label_dim).float()
                pred_x0 = net(x_hifu, x_t, sigma, class_labels=class_id)
                # Fix AMP Overflow in validation as well
                sigma_f32 = sigma.float()
                w = 1.0 / (sigma_f32 ** 2) + 1.0 / (sigma_data ** 2)
                w = torch.clamp(w, max=1000.0)
                val_loss_batch = (w * (pred_x0.float() - x_clean.float()) ** 2).mean().item() * B
                if math.isnan(val_loss_batch) or math.isinf(val_loss_batch):
                    continue
                val_loss += val_loss_batch
                if i in sample_indices:
                    gaussian_noise = torch.randn(B, 1, H, W, device=device)
                    pred = edm_sample_ode(
                        net,
                        x_hifu,
                        gaussian_noise,
                        steps=10,
                        sigma_min=sigma_min,
                        sigma_max=sigma_max,
                        class_labels=class_id,
                        visual=False
                    )
                    pred = pred.clamp(-1, 1)  # 保证和输入分布一致
                    # SSIM and PSNR are evaluation metrics, not losses.
                    # Use them directly to measure quality, do not invert or subtract.
                    batch_ssim = ssim(pred, x_clean).item()
                    batch_psnr = calculate_psnr(pred, x_clean).item()
                    # Build rows per modality instead of per sample
                    row_interf = torch.cat([x_hifu[b].clamp(-1, 1) for b in range(B)], dim=2)
                    row_label  = torch.cat([x_clean[b].clamp(-1, 1) for b in range(B)], dim=2)
                    row_pred   = torch.cat([pred[b].clamp(-1, 1) for b in range(B)], dim=2)
                    merged_img = torch.cat([row_interf, row_label, row_pred], dim=1)
                    if wandb is not None:
                        wandb_log({
                            "val/sample": [wandb.Image(merged_img, caption=f"Epoch {epoch} [Interf | Label | Pred]")]
                        })
                    total_psnr += batch_psnr
                    total_ssim += batch_ssim
                i += 1
                pbar_val.set_postfix({"val_loss": f"{val_loss / ((i) * batch_size):.4f}"})
            val_loss /= len(val_loader.dataset)
            if len(sample_indices) > 0:
                val_psnr = total_psnr / len(sample_indices)
                val_ssim = total_ssim / len(sample_indices)
            else:
                val_psnr = 0.0
                val_ssim = 0.0
        scheduler.step()
        current_lr = optim.param_groups[0]['lr']

        wandb_log({
            "val/loss_epoch": val_loss,
            "val/psnr_epoch": val_psnr,
            "val/ssim_epoch": val_ssim,
            "train/lr": current_lr,
            "epoch": epoch
        })
        combined_metric = (val_psnr + val_ssim) / 2
        # === Save checkpoint ===
        ckpt = {
            "epoch": epoch,
            "net": net.state_dict(),
            "ema": ema.shadow,
            "optim": optim.state_dict()
        }
        ckpt_latest_path = os.path.join(out_dir, "ckpt_latest.pt")
        torch.save(ckpt, ckpt_latest_path)
        if combined_metric > best_metric:
            best_metric = combined_metric
            ckpt_best_path = os.path.join(out_dir, f"ckpt_best.pt")
            torch.save(ckpt, ckpt_best_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="hifu_mhc_diff/config/teacher_mhc_release.yaml")
    parser.add_argument("--gpu", type=int, default=2)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    cfg = OmegaConf.load(args.config)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = cfg.out_dir + "_" + timestamp.replace(":", "").replace("-", "")
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy(args.config, os.path.join(out_dir, "train_config.yaml"))
    shutil.copy(__file__, os.path.join(out_dir, "01_train_teacher_exp.py"))

    train(
        datasets=cfg.datasets,
        out_dir=out_dir,
        img_size=cfg.img_size,
        batch_size=cfg.batch_size,
        epochs=cfg.epochs,
        num_workers=cfg.num_workers,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        sigma_data=cfg.sigma_data,
        use_lpips=cfg.use_lpips,
        amp=cfg.amp,
        load_pretrained=cfg.load_pretrained,
        pretrained_path=getattr(cfg, "pretrained_path", None),
        device=device,
        project=cfg.project,
        run_name=cfg.run_name,
        encoder_cfg=cfg.encoder,
        teacher_cfg=cfg.teacher,
        mixture_sigma=cfg.mixture_sigma,
        sigma_min = cfg.sigma_min,
        sigma_max=cfg.sigma_max
    )

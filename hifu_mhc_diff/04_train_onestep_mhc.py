import argparse
import datetime
import os
from pathlib import Path
import shutil

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
from omegaconf import OmegaConf

from hifu_mhc_diff.dataset.dataset_HIFU import PairedNPYDataset
# Change 1: Use encoder from training.network_hifu (consistent with network_hifu_mhc)
from hifu_mhc_diff.training.network_hifu import NAFHIFUEncoder

try:
    import wandb
except ImportError:
    wandb = None

# Change 2: Use EDMPrecond from network_hifu_mhc
from hifu_mhc_diff.training.network_hifu_mhc import EDMPrecond, HIFUIntNetwork
from hifu_mhc_diff.modeling_utils import encode_labels, get_fixed_generator_sigma
from hifu_mhc_diff.loss import GeneratorLoss, DenoisingLoss

from torch.cuda.amp import autocast, GradScaler
from torchvision.utils import make_grid
from hifu_mhc_diff.ssim import ssim, calculate_psnr


def get_lr_lambda(warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        else:
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.1415926535))).item()

    return lr_lambda


def load_state_dict_partial(model: nn.Module, state_dict: dict):
    model_dict = model.state_dict()
    matched = {k: v for k, v in state_dict.items() if k in model_dict and model_dict[k].shape == v.shape}
    model_dict.update(matched)
    model.load_state_dict(model_dict, strict=False)
    return list(matched.keys())


def main():
    args = parse_args()
    # 兼容处理 gpu 参数 (无论是 "0" 还是 "0,1")
    device_ids = [int(x) for x in args.gpu.split(',')]
    device = torch.device(f"cuda:{device_ids[0]}" if torch.cuda.is_available() else "cpu")

    cfg = OmegaConf.load(args.config)

    # Dataset directory: prefer datasets.paired_dir else datasets.root
    paired_dir = cfg.datasets.paired_dir if hasattr(cfg.datasets, "paired_dir") else cfg.datasets.root
    if paired_dir is None:
        raise RuntimeError("No dataset directory found in config under datasets.paired_dir or datasets.root")

    # Dataset and dataloader
    train_dataset = PairedNPYDataset(
        paired_dir,
        crop=cfg.datasets.crop,
        augment=cfg.datasets.augment,
        split='train'
    )
    batch_size = cfg.batch_size
    num_workers = cfg.num_workers
    timestep = cfg.timestep

    # 【修改 1】增加 drop_last=True，防止 AMP 在最后一个小 Batch 报错
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    # Validation Dataset
    val_dataset = PairedNPYDataset(
        paired_dir,
        crop=cfg.datasets.crop,
        augment=False,
        split='val'
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    # Models from teacher config (MHC UNet via EDMPrecond)
    teacher_cfg = dict(cfg.teacher)
    encoder_cfg = dict(cfg.encoder)
    label_dim = int(teacher_cfg["label_dim"])

    print(f"Using conditional label_dim={label_dim}")

    # Load pretrained encoder and generator from checkpoints
    ckpt_path = cfg.pretrained_path
    if not hasattr(cfg, "pretrained_path") or not os.path.isfile(cfg.pretrained_path):
        raise RuntimeError("No pretrained_path found or file missing in config.")
    use_ema = cfg.use_ema
    ckpt = torch.load(ckpt_path, map_location="cpu")
    container_net = HIFUIntNetwork(encoder_cfg, teacher_cfg)

    # 2. 加载 Base 权重 (恢复 Parameters 和 Buffers)
    if "net" in ckpt:
        print(f"Loading full network state from Epoch {ckpt.get('epoch', '?')}...")
        container_net.load_state_dict(ckpt["net"], strict=True)
    else:
        # 兼容逻辑：如果 ckpt 是旧格式，这里可以保留手动加载，或者报错
        raise RuntimeError("Checkpoint format mismatch: Key 'net' not found.")

    # 3. 处理 EMA (如果有)
    if use_ema and "ema" in ckpt:
        print(">> Loading EMA weights into the container network...")
        container_net.load_state_dict(ckpt["ema"], strict=False)

    # 4. “拆快递”：提取组件给 One-Step 训练使用
    encoder = container_net.encoder
    generator = container_net.teacher  # 这就是你的 Student Generator

    # 5. 初始化 mu_real 和 mu_fake (必须是独立的新实例)
    mu_real = EDMPrecond(**teacher_cfg)
    mu_fake = EDMPrecond(**teacher_cfg)

    # 从已经加载好权重的 generator 复制参数
    mu_real.load_state_dict(generator.state_dict())
    mu_fake.load_state_dict(generator.state_dict())

    # 6. 移动到 GPU
    encoder = encoder.to(device)
    generator = generator.to(device)
    mu_real = mu_real.to(device)
    mu_fake = mu_fake.to(device)

    # 释放临时容器
    del container_net

    generator.requires_grad_(True).train()
    mu_fake.requires_grad_(True).train()
    mu_real.requires_grad_(False).eval()
    encoder.requires_grad_(False).train()

    # Optimizers
    lr = cfg.lr
    weight_decay = cfg.weight_decay

    optimizer_g = AdamW(
        list(generator.parameters()),
        lr=lr,
        weight_decay=weight_decay
    )

    optimizer_d = AdamW(mu_fake.parameters(), lr=lr, weight_decay=weight_decay)

    epochs = cfg.epochs

    use_amp = bool(cfg.amp)
    scaler_g = GradScaler(enabled=use_amp)
    scaler_d = GradScaler(enabled=use_amp)

    # Instantiate loss objects
    loss_g = GeneratorLoss(timesteps=timestep, lambda_reg=cfg.dmd_loss_lambda)
    loss_d = DenoisingLoss()
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # Output directory
    out_dir = cfg.out_dir
    out_dir = Path(f"{out_dir}_{timestamp}_mhc")
    out_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy(args.config, out_dir / 'train_config.yaml')
    shutil.copy(__file__, os.path.join(out_dir, "04_train_onestep_mhc.py"))

    # Wandb init
    use_wandb = False
    if 'project' in cfg and wandb is not None:
        use_wandb = True
        run_name = cfg.run_name
        wandb.init(project=cfg.project, name=f"{run_name}_{timestamp}",
                   config=OmegaConf.to_container(cfg, resolve=True))

    best_val_ssim = -1.0
    total_steps = epochs * len(train_loader)
    warmup_steps = int(total_steps * 0.05)
    lr_lambda_func = get_lr_lambda(warmup_steps, total_steps)
    scheduler_g = torch.optim.lr_scheduler.LambdaLR(optimizer_g, lr_lambda=lr_lambda_func)
    scheduler_d = torch.optim.lr_scheduler.LambdaLR(optimizer_d, lr_lambda=lr_lambda_func)

    start_epoch = 0

    if args.resume and os.path.isfile(args.resume):
        print(f"Resuming training from checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)

        start_epoch = ckpt['epoch']
        print(f"Resuming from Epoch {start_epoch}")

        generator.load_state_dict(ckpt['generator_state_dict'])
        mu_fake.load_state_dict(ckpt['mu_fake_state_dict'])
        encoder.load_state_dict(ckpt['encoder'])

        optimizer_g.load_state_dict(ckpt['optimizer_g_state_dict'])
        optimizer_d.load_state_dict(ckpt['optimizer_d_state_dict'])

        steps_done = start_epoch * len(train_loader)
        print(f"Fast-forwarding scheduler for {steps_done} steps...")

        for _ in range(steps_done):
            scheduler_g.step()
            scheduler_d.step()
    else:
        if args.resume:
            print(f"Warning: Checkpoint not found at {args.resume}, starting from scratch.")

    for epoch in range(start_epoch, epochs):
        generator.train()
        mu_fake.train()
        train_losses_g = []
        train_losses_d = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} Train")

        for z_ref, cond, y_ref, class_id, _ in pbar:
            z_ref = z_ref.to(device)
            cond = cond.to(device)
            cond_enc = encoder(cond)
            y_ref = y_ref.to(device)
            class_id = class_id.to(device)
            class_id = class_id[:, 0, 0, 0].long().to(device)
            if label_dim == 0:
                class_ids_enc = None
            else:
                class_ids_enc = encode_labels(class_id, label_dim).to(device)

            z_rand = torch.randn_like(z_ref)

            generator_sigma = get_fixed_generator_sigma(z_ref.shape[0], device=device)
            z_rand_scaled = z_rand * generator_sigma[0, 0]
            z_ref_scaled = z_ref * generator_sigma[0, 0]

            inputs = torch.cat([z_rand_scaled, cond_enc], dim=1)  # random noise + cond
            inputs_ref = torch.cat([z_ref_scaled, cond_enc], dim=1)

            # =================== Update Generator ===================
            optimizer_g.zero_grad(set_to_none=True)

            with autocast(enabled=use_amp):
                # Forward generator
                x = generator(inputs, generator_sigma, class_labels=class_ids_enc)
                x_ref = generator(inputs_ref, generator_sigma, class_labels=class_ids_enc)
                l_g, rec_loss = loss_g(mu_real, mu_fake, x, x_ref, y_ref, cond_enc, class_ids_enc)

            if use_amp:
                scaler_g.scale(l_g).backward()
                # 【修改 2】关键修复：在 step 之前必须 unscale，否则 clip_grad_norm 无效或报错
                scaler_g.unscale_(optimizer_g)
                # 【修改 3】降低 max_norm (10.0 -> 1.0) 以获得更稳定的训练
                torch.nn.utils.clip_grad_norm_(list(generator.parameters()), max_norm=1.0)
                scaler_g.step(optimizer_g)
                scaler_g.update()
            else:
                l_g.backward()
                torch.nn.utils.clip_grad_norm_(list(generator.parameters()), max_norm=1.0)
                optimizer_g.step()

            scheduler_g.step()

            # ================= Update Discriminator (mu_fake) =================
            t = torch.randint(1, timestep, (x.shape[0],), device=device, dtype=torch.long)

            optimizer_d.zero_grad(set_to_none=True)

            with autocast(enabled=use_amp):
                # 注意：这里需要 detach x，防止梯度回传到 Generator
                l_d = loss_d(mu_fake, x.detach(), t, cond_enc, class_ids_enc)

            if use_amp:
                scaler_d.scale(l_d).backward()
                # 【修改 2】同上，先 unscale
                scaler_d.unscale_(optimizer_d)
                torch.nn.utils.clip_grad_norm_(mu_fake.parameters(), max_norm=1.0)
                scaler_d.step(optimizer_d)
                scaler_d.update()
            else:
                l_d.backward()
                torch.nn.utils.clip_grad_norm_(mu_fake.parameters(), max_norm=1.0)
                optimizer_d.step()

            scheduler_d.step()

            # Logging
            train_losses_g.append(l_g.item())
            train_losses_d.append(l_d.item())
            pbar.set_postfix(gen_loss=f"{l_g.item():.4f}", denoise_loss=f"{l_d.item():.4f}")

            if use_wandb:
                wandb.log({
                    'gen_loss_step': l_g.item(),
                    'rec_lpips_loss_g': rec_loss.item(),
                    'denoise_loss_step': l_d.item(),
                })

        avg_train_loss_g = sum(train_losses_g) / len(train_losses_g)
        avg_train_loss_d = sum(train_losses_d) / len(train_losses_d)

        tqdm.write(
            f"Epoch {epoch + 1} train gen loss: {avg_train_loss_g:.4f}, train denoise loss: {avg_train_loss_d:.4f}")

        if use_wandb:
            wandb.log({
                'epoch': epoch + 1,
                'train_gen_loss': avg_train_loss_g,
                'train_denoise_loss': avg_train_loss_d,
            })

        # === Validation ===
        generator.eval()
        val_psnr_list = []
        val_ssim_list = []

        with torch.no_grad():
            pbar_val = tqdm(val_loader, desc=f"Epoch {epoch + 1} Val")
            for i, (z_ref, cond, y_ref, class_id, _) in enumerate(pbar_val):
                z_ref = z_ref.to(device)
                cond_img = cond.to(device)
                cond_enc = encoder(cond_img)
                y_ref = y_ref.to(device)

                class_id = class_id.to(device)
                class_id = class_id[:, 0, 0, 0].long()

                if label_dim == 0:
                    class_ids_enc = None
                else:
                    class_ids_enc = encode_labels(class_id, label_dim).to(device)

                z_rand = torch.randn_like(z_ref)
                generator_sigma = get_fixed_generator_sigma(z_ref.shape[0], device=device)
                z_rand_scaled = z_rand * generator_sigma[0, 0]

                # Generate
                inputs = torch.cat([z_rand_scaled, cond_enc], dim=1)
                x_fake = generator(inputs, generator_sigma, class_labels=class_ids_enc)
                x_fake = x_fake.clamp(-1, 1)

                # Metrics
                val_psnr = calculate_psnr(x_fake, y_ref)
                val_ssim = ssim(x_fake, y_ref)

                val_psnr_list.append(val_psnr.item())
                val_ssim_list.append(val_ssim.item())

                # Visualize first batch
                if i == 0 and use_wandb:
                    n_vis = min(8, x_fake.shape[0])

                    row_cond = torch.cat([cond_img[b] for b in range(n_vis)], dim=2)
                    row_gt = torch.cat([y_ref[b] for b in range(n_vis)], dim=2)
                    row_pred = torch.cat([x_fake[b] for b in range(n_vis)], dim=2)

                    # Stack vertically: Cond, GT, Pred
                    merged_img = torch.cat([row_cond, row_gt, row_pred], dim=1)
                    merged_img = (merged_img + 1) / 2
                    merged_img = merged_img.clamp(0, 1)

                    wandb.log({
                        "val/sample": [
                            wandb.Image(merged_img, caption=f"Epoch {epoch + 1} [Top:Cond | Mid:GT | Bot:Pred]")]
                    })

        avg_val_psnr = sum(val_psnr_list) / len(val_psnr_list) if val_psnr_list else 0.0
        avg_val_ssim = sum(val_ssim_list) / len(val_ssim_list) if val_ssim_list else 0.0

        tqdm.write(f"Epoch {epoch + 1} Val PSNR: {avg_val_psnr:.4f}, SSIM: {avg_val_ssim:.4f}")

        if use_wandb:
            wandb.log({
                'val_psnr': avg_val_psnr,
                'val_ssim': avg_val_ssim,
                'lr_g': optimizer_g.param_groups[0]['lr'],  # 记录 LR
                'lr_d': optimizer_d.param_groups[0]['lr']
            })

        generator.train()

        # Save latest checkpoint
        latest_ckpt_path = out_dir / 'latest_student.pt'
        torch.save({
            'epoch': epoch + 1,
            'generator_state_dict': generator.state_dict(),
            'mu_fake_state_dict': mu_fake.state_dict(),
            'optimizer_g_state_dict': optimizer_g.state_dict(),
            'optimizer_d_state_dict': optimizer_d.state_dict(),
            'train_gen_loss': avg_train_loss_g,
            "encoder": encoder.state_dict(),
            'cfg': OmegaConf.to_container(cfg, resolve=True),
        }, latest_ckpt_path)

        # Save best checkpoint if improved
        if avg_val_ssim > best_val_ssim:
            best_val_ssim = avg_val_ssim
            best_ckpt_path = out_dir / 'best_student.pt'
            torch.save({
                'epoch': epoch + 1,
                'generator_state_dict': generator.state_dict(),
                'mu_fake_state_dict': mu_fake.state_dict(),
                'optimizer_g_state_dict': optimizer_g.state_dict(),
                'optimizer_d_state_dict': optimizer_d.state_dict(),
                'scheduler_g_state_dict': scheduler_g.state_dict(),
                'scheduler_d_state_dict': scheduler_d.state_dict(),
                'train_gen_loss': avg_train_loss_g,
                "encoder": encoder.state_dict(),
                'cfg': OmegaConf.to_container(cfg, resolve=True),
            }, best_ckpt_path)
            print(f"New best model saved at epoch {epoch + 1} with Val SSIM {avg_val_ssim:.4f}")

    if use_wandb:
        wandb.finish()


def parse_args():
    parser = argparse.ArgumentParser()
    # Updated default config recommendation for MHC
    parser.add_argument('--config', type=str, default="hifu_mhc_diff/config/student_mhc_release.yaml",
                        help='Path to config yaml')
    parser.add_argument('--resume', type=str,
                        default="",
                        help="Path to checkpoint to resume from (e.g., runs/latest_ckpt.pt)")
    parser.add_argument('--gpu', type=str, default='0', help='Comma separated GPU ids, e.g. "0,1"')
    return parser.parse_args()


if __name__ == '__main__':
    main()
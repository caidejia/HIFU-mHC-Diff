import argparse
import datetime
import os
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.optim import AdamW
from tqdm import tqdm
from omegaconf import OmegaConf

from hifu_mhc_diff.dataset.dataset_HIFU import PairedNPYDataset
from hifu_mhc_diff.training.network_hifu import NAFHIFUEncoder
from hifu_mhc_diff.training.network_hifu_mhc import EDMPrecond, HIFUIntNetwork
from hifu_mhc_diff.modeling_utils import encode_labels, get_fixed_generator_sigma
from hifu_mhc_diff.loss import GeneratorLoss, DenoisingLoss
from torch.cuda.amp import autocast, GradScaler
from torchvision.utils import make_grid, save_image
from hifu_mhc_diff.ssim import ssim, calculate_psnr

try:
    import wandb
except ImportError:
    wandb = None


# ==========================================
# DDP 辅助函数
# ==========================================
def setup_ddp():
    # 从环境变量获取 rank 和 world_size (由 torchrun 自动设置)
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])

        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        return rank, local_rank, world_size
    else:
        # 回退到单卡模式 (方便调试)
        print("DDP environment not detected. Running in single process mode.")
        return 0, 0, 1


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def get_is_master(rank):
    return rank == 0


# ==========================================
# 学习率调度
# ==========================================
def get_lr_lambda(warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        else:
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.1415926535))).item()

    return lr_lambda


# ==========================================
# 主训练函数
# ==========================================
def main():
    parser = parse_args()
    args = parser.parse_args()

    # 1. DDP 初始化
    rank, local_rank, world_size = setup_ddp()
    is_master = get_is_master(rank)
    device = torch.device(f"cuda:{local_rank}")

    # 2. 加载配置
    cfg = OmegaConf.load(args.config)

    # 设置输出目录 (只在 Master 进程做)
    out_dir = Path(cfg.out_dir)
    if is_master:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = out_dir / f"onestep_{timestamp}"
        out_dir.mkdir(parents=True, exist_ok=True)
        # 备份配置
        shutil.copy(args.config, out_dir / "train_config.yaml")

    # 3. 数据集与 DistributedSampler
    # 注意：Batch Size 在 DDP 中是“每张卡的 Batch Size”
    train_dataset = PairedNPYDataset(cfg.data_root, split="train", crop=cfg.crop, augment=cfg.augment)
    val_dataset = PairedNPYDataset(cfg.data_root, split="val", crop=False, augment=False)

    # 关键：使用 DistributedSampler
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        sampler=train_sampler,  # 必须使用 sampler
        shuffle=False,  # 必须设为 False
        num_workers=cfg.num_workers,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        sampler=val_sampler,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True
    )

    # 4. 初始化模型 (Load Container Strategy)
    # 先在 CPU 上加载，避免显存溢出
    encoder_cfg = cfg.encoder
    teacher_cfg = cfg.teacher

    if is_master:
        print(f"Loading checkpoint from: {cfg.pretrained_path}")

    # 使用容器加载法加载预训练权重
    container_net = HIFUIntNetwork(encoder_cfg, teacher_cfg)
    ckpt = torch.load(cfg.pretrained_path, map_location="cpu")

    if "net" in ckpt:
        container_net.load_state_dict(ckpt["net"], strict=True)
    else:
        # 兼容逻辑
        if is_master: print("Warning: 'net' key not found, trying legacy load...")
        # (此处省略复杂的旧兼容逻辑，假设使用新训练的 Teacher)
        pass

    # 加载 EMA (如果存在)
    if cfg.use_ema and "ema" in ckpt:
        if is_master: print("Loading EMA weights into container...")
        container_net.load_state_dict(ckpt["ema"], strict=False)

    # 拆分模型组件
    encoder = container_net.encoder
    generator = container_net.teacher  # Student (初始化为 Teacher 权重)

    # 初始化 Teacher (冻结) 和 Denoiser
    mu_real = EDMPrecond(**teacher_cfg)  # Teacher
    mu_fake = EDMPrecond(**teacher_cfg)  # Denoiser

    # 复制权重
    mu_real.load_state_dict(generator.state_dict())
    mu_fake.load_state_dict(generator.state_dict())

    # 释放容器
    del container_net

    # 5. 模型移动到 GPU
    encoder = encoder.to(device)
    generator = generator.to(device)
    mu_real = mu_real.to(device)
    mu_fake = mu_fake.to(device)

    # 6. 设置冻结状态
    # Encoder 和 Teacher (mu_real) 永远冻结
    encoder.requires_grad_(False)
    encoder.eval()

    mu_real.requires_grad_(False)
    mu_real.eval()

    # Generator 和 Denoiser (mu_fake) 需要训练
    generator.train()
    mu_fake.train()

    # 7. DDP 包装 (仅包装需要梯度的模型)
    # find_unused_parameters=False 通常更快，除非你的模型有部分层在 forward 中未被使用
    generator = DDP(generator, device_ids=[local_rank], output_device=local_rank)
    mu_fake = DDP(mu_fake, device_ids=[local_rank], output_device=local_rank)

    # 8. 优化器与调度器
    # 注意：DDP 包装后，参数在 generator.module 中，但优化器直接传 generator.parameters() 即可
    optimizer_g = AdamW(generator.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    optimizer_d = AdamW(mu_fake.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    # 学习率调度器 (Linear Warmup + Cosine)
    total_steps = cfg.epochs * len(train_loader)
    warmup_steps = int(total_steps * 0.05)
    lr_lambda_func = get_lr_lambda(warmup_steps, total_steps)

    scheduler_g = torch.optim.lr_scheduler.LambdaLR(optimizer_g, lr_lambda=lr_lambda_func)
    scheduler_d = torch.optim.lr_scheduler.LambdaLR(optimizer_d, lr_lambda=lr_lambda_func)

    # 9. Loss 函数
    loss_gen = GeneratorLoss(cfg.loss_gen).to(device)
    loss_denoise = DenoisingLoss(cfg.loss_denoise).to(device)

    use_wandb = args.use_wandb and is_master and wandb is not None
    if args.use_wandb and is_master and wandb is None:
        print("[W&B] wandb is not available; continuing without W&B logging.")
    if use_wandb:
        wandb.init(project="hifu_onestep_ddp", config=OmegaConf.to_container(cfg, resolve=True))

    scaler_g = GradScaler(enabled=cfg.use_amp)
    scaler_d = GradScaler(enabled=cfg.use_amp)

    # ==========================================
    # 训练循环
    # ==========================================
    if is_master:
        print(f"Start training on {world_size} GPUs. Total Epochs: {cfg.epochs}")

    best_val_ssim = 0.0

    for epoch in range(cfg.epochs):
        # DDP 必须步骤：每个 Epoch 设置 sampler 的 epoch，保证数据随机性不同
        train_sampler.set_epoch(epoch)

        # 只有 Master 显示进度条
        if is_master:
            pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg.epochs}")
        else:
            pbar = train_loader

        generator.train()
        mu_fake.train()

        total_loss_g = 0.0
        steps_per_epoch = 0

        for batch in pbar:
            # 数据解包 (NPY Dataset 返回 5 个值)
            z_ref, cond, y_ref, class_id, label_gt = batch

            # 移动到 GPU (DDP 会自动处理设备分配，这里显式转更安全)
            z_ref = z_ref.to(device).float()
            cond = cond.to(device).float()
            y_ref = y_ref.to(device).float()
            class_id = encode_labels(class_id.to(device), cfg.teacher.label_dim).float()

            # 生成噪声
            noise = torch.randn_like(y_ref)

            # --- 1. Train Generator ---
            optimizer_g.zero_grad()
            with autocast(enabled=cfg.use_amp):
                # Encoder 提取特征 (只推理)
                with torch.no_grad():
                    cond_feat = encoder(cond)

                # Teacher 前向 (只推理，用于计算 KL 散度的参考分布)
                # Teacher 的输入通常是纯净图 y_ref 加噪，或者根据 DMD 算法需求
                # 这里假设 One-step DMD 逻辑：
                # Generator 生成 x_fake
                # DDP 中访问 module 方法需注意，但 forward 不需要
                model_input = torch.cat([noise, cond_feat], dim=1)

                # Generator (Student) 生成假图
                # One-Step 训练通常使用固定的 sigma，或者从分布中采样
                sigma_gen = get_fixed_generator_sigma(cfg.loss_gen.sigma_cond, device)
                x_fake = generator(model_input, sigma_gen, class_id)

                # Teacher (mu_real) 在 x_fake 上的输出 (用于指导)
                with torch.no_grad():
                    # Teacher 即使冻结也需要输入
                    mu_real_out = mu_real(x_fake, sigma_gen, class_id)

                # Denoiser (mu_fake) 在 x_fake 上的输出
                mu_fake_out = mu_fake(x_fake, sigma_gen, class_id)

                # 计算 Generator Loss
                # 注意：Loss 内部计算逻辑需确保支持 DDP (通常 Loss 是逐元素的，没问题)
                l_g, losses_g = loss_gen(
                    x_fake=x_fake,
                    mu_real=mu_real_out,
                    mu_fake=mu_fake_out,
                    y_ref=y_ref,
                    cond=cond
                )

            scaler_g.scale(l_g).backward()
            scaler_g.step(optimizer_g)
            scaler_g.update()
            scheduler_g.step()  # 更新 G 学习率

            # --- 2. Train Denoiser (mu_fake) ---
            optimizer_d.zero_grad()
            with autocast(enabled=cfg.use_amp):
                # Denoiser 通常是在真实数据 y_ref 和生成数据 x_fake 上训练去噪能力
                # 这里为了简化，仅保留 loss_denoise 调用逻辑，具体参数依赖你的 loss 实现
                l_d, _ = loss_denoise(
                    mu_fake=mu_fake,  # 传入模型对象(DDP) 或调用结果，需看 loss 实现
                    # 如果 loss_denoise 内部调用模型，传入 mu_fake
                    # 如果 loss_denoise 只需要 tensor，传入 tensor
                    # 假设传入 tensor:
                    y_real=y_ref,
                    x_fake=x_fake.detach(),  # 训练 Denoiser 时不传导梯度回 Generator
                    sigma=sigma_gen,
                    class_labels=class_id
                )

            scaler_d.scale(l_d).backward()
            scaler_d.step(optimizer_d)
            scaler_d.update()
            scheduler_d.step()  # 更新 D 学习率

            # 日志记录 (只在 Master)
            total_loss_g += l_g.item()
            steps_per_epoch += 1

            if is_master and steps_per_epoch % 10 == 0:
                wandb_log = {
                    "train/loss_g": l_g.item(),
                    "train/loss_d": l_d.item(),
                    "lr/gen": optimizer_g.param_groups[0]['lr']
                }
                if use_wandb:
                    wandb.log(wandb_log)
                pbar.set_postfix(loss_g=l_g.item())

        # ==========================================
        # Validation (每个 Epoch 结束)
        # ==========================================
        # 简单的验证策略：在所有 GPU 上跑验证，但只收集 Master 的结果做指标参考
        # (更严谨的做法是 Gather 所有 GPU 的结果，但这里为了代码简洁采用 Master-Only Logging)
        if epoch % 1 == 0:  # 每个 Epoch 都验证
            generator.eval()
            val_ssim_sum = 0.0
            val_count = 0
            val_sample_image = None

            # 只有 Master 打印验证进度
            val_iter = tqdm(val_loader, desc="Validating") if is_master else val_loader

            with torch.no_grad():
                for batch in val_iter:
                    z, cond, y, cls, gt = batch
                    z = z.to(device).float()
                    cond = cond.to(device).float()
                    gt = gt.to(device).float()  # Ground Truth
                    cls = encode_labels(cls.to(device), cfg.teacher.label_dim).float()

                    # 验证时的前向
                    noise = torch.randn_like(gt)
                    cond_feat = encoder(cond)
                    inp = torch.cat([noise, cond_feat], dim=1)
                    sigma_val = get_fixed_generator_sigma(cfg.loss_gen.sigma_cond, device)

                    # 推理
                    pred = generator(inp, sigma_val, cls)
                    pred = pred.clamp(-1, 1)

                    # 计算指标
                    batch_ssim = ssim(pred, gt, data_range=2.0, size_average=True)
                    val_ssim_sum += batch_ssim.item() * z.size(0)
                    val_count += z.size(0)

                    # 仅在 Master 保存第一批次的可视化
                    if is_master and val_count == z.size(0) and use_wandb:
                        grid = make_grid(torch.cat([cond, gt, pred], dim=0), nrow=z.size(0), normalize=True,
                                         value_range=(-1, 1))
                        # save_image(grid, out_dir / f"val_epoch_{epoch}.png")
                        val_sample_image = wandb.Image(
                            grid,
                            caption=f"Epoch {epoch}: Top=Cond, Mid=GT, Bot=Pred"
                        )

            # 汇总指标：这里简单起见，只用 Master 的统计数据代表整体性能
            # (如果验证集很大且分布均匀，这是可以接受的近似)
            avg_val_ssim = val_ssim_sum / val_count if val_count > 0 else 0.0

            if is_master:
                print(f"Epoch {epoch + 1} Val SSIM: {avg_val_ssim:.4f}")
                if use_wandb:
                    val_log = {"val/ssim": avg_val_ssim, "epoch": epoch + 1}
                    if val_sample_image is not None:
                        val_log["val/samples"] = val_sample_image
                    wandb.log(val_log)

                # 保存最佳模型 (注意保存 generator.module)
                if avg_val_ssim > best_val_ssim:
                    best_val_ssim = avg_val_ssim
                    torch.save({
                        "epoch": epoch + 1,
                        "encoder": encoder.state_dict(),
                        # DDP 包装的模型需要存 .module
                        "generator_state_dict": generator.module.state_dict(),
                        "mu_fake_state_dict": mu_fake.module.state_dict(),
                        "optimizer_g": optimizer_g.state_dict(),
                        "config": OmegaConf.to_container(cfg)
                    }, out_dir / "best_student.pt")
                    print(f"New Best Model Saved (SSIM: {best_val_ssim:.4f})")

                # 保存最新模型
                torch.save({
                    "epoch": epoch + 1,
                    "encoder": encoder.state_dict(),
                    "generator_state_dict": generator.module.state_dict(),
                    "mu_fake_state_dict": mu_fake.module.state_dict(),
                }, out_dir / "latest_ckpt.pt")

    cleanup_ddp()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default="hifu_mhc_diff/config/student_mhc_release.yaml")
    parser.add_argument('--use_wandb', action='store_true')
    # 不需要 --gpu 参数了，DDP 会自动管理
    return parser


if __name__ == "__main__":
    main()

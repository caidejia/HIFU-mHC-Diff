import numpy as np
import torch
import torch.nn as nn
import math
from torch.nn.functional import silu
from hifu_mhc_diff.torch_utils import persistence


# ==========================================
# 辅助工具
# ==========================================


def check_nan(tensor, name):
    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
        print(f"NaN/Inf detected in {name}")
        return True
    return False

def sinkhorn_knopp_projection(matrix, iterations=20):
    with torch.cuda.amp.autocast(enabled=False):
        check_nan(matrix, "sinkhorn_input_raw")
        # 强制 float32 以避免 FP16 下 1e-12 溢出导致 NaN
        original_dtype = matrix.dtype
        matrix = matrix.float()
        
        # Clamping for stability: exp(30) is huge but safe in float32. 
        # Prevents Inf which turns into NaN during division.
        matrix = torch.clamp(matrix, min=-30.0, max=30.0)
    
        matrix = matrix - torch.max(matrix, dim=2, keepdim=True)[0]
        M = torch.exp(matrix)
        for _ in range(iterations):
            M = M / (M.sum(dim=2, keepdim=True) + 1e-12)
            M = M / (M.sum(dim=1, keepdim=True) + 1e-12)
        
        res = M.to(original_dtype)
        check_nan(res, "sinkhorn_output")
        return res


@persistence.persistent_class
class MultiStreamAdapter(torch.nn.Module):
    def __init__(self, op, n_stream=4):
        super().__init__()
        self.op = op
        self.n = n_stream

    def forward(self, x):
        # 输入 x: [B, n * C, H, W]
        B, nC, H, W = x.shape
        C = nC // self.n
        # 【修复点 1】：使用 reshape 解决内存不连续导致的 view 报错
        x = x.reshape(B * self.n, C, H, W)
        x = self.op(x)
        # 获取处理后的输出维度，重新展开
        _, outC, outH, outW = x.shape
        return x.reshape(B, self.n * outC, outH, outW)


@persistence.persistent_class
class MHCLayer(torch.nn.Module):
    def __init__(self, channels, n=4):
        super().__init__()
        self.n = n
        # phi_pre/post 现在输出 n 个权重，对应 n 个流
        self.phi_res = nn.Conv2d(n * channels, n * n, kernel_size=1)
        self.phi_pre = nn.Conv2d(n * channels, n, kernel_size=1)
        self.phi_post = nn.Conv2d(n * channels, n, kernel_size=1)

        self.b_res = nn.Parameter(torch.eye(n).reshape(1, n * n, 1, 1))
        
        # Init b_pre to ensure sigmoid(b_pre) approx 1/n
        # val = log(p / (1-p)) where p = 1/n
        p = 1.0 / n
        init_pre = math.log(p / (1.0 - p))
        self.b_pre = nn.Parameter(torch.full((1, n, 1, 1), init_pre))
        
        # Init b_post to -6.0 (sigmoid(-6) -> 0). Zero-gamma initialization style.
        # This starts the residual branch as Identity (nearly), reducing initial variance.
        self.b_post = nn.Parameter(torch.full((1, n, 1, 1), -6.0))
        
        self.alpha = nn.Parameter(torch.full((3,), 0.01))

    @torch.cuda.amp.autocast(enabled=False)
    def forward(self, x):
        x = x.float() # Enforce Float32
        
        B, nC, H, W = x.shape
        # 结果形状均为 [B, n, H, W] 或 [B, n, n, H, W]
        h_res = sinkhorn_knopp_projection(
            (self.alpha[0] * self.phi_res(x) + self.b_res).reshape(B, self.n, self.n, H, W))
        h_pre = torch.sigmoid(self.alpha[1] * self.phi_pre(x) + self.b_pre)  # [B, n, H, W]
        h_post = (2.0 * torch.sigmoid(self.alpha[2] * self.phi_post(x) + self.b_post))  # [B, n, H, W]
        
        check_nan(h_res, "MHCLayer_h_res")
        check_nan(h_pre, "MHCLayer_h_pre")
        check_nan(h_post, "MHCLayer_h_post")
        return h_res, h_pre, h_post


@persistence.persistent_class
class MHCUNetBlock(torch.nn.Module):
    def __init__(self, in_channels, out_channels, n_stream=4, **unet_kwargs):
        super().__init__()
        self.n = n_stream
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.mhc_mapping = MHCLayer(in_channels, n=n_stream)

        if in_channels != out_channels:
            from hifu_mhc_diff.training.network_hifu import Conv2d
            self.skip_conv = MultiStreamAdapter(Conv2d(in_channels, out_channels, kernel=1), n_stream=n_stream)
        else:
            self.skip_conv = nn.Identity()

        from hifu_mhc_diff.training.network_hifu import UNetBlock
        self.f_op = UNetBlock(in_channels=in_channels, out_channels=out_channels, **unet_kwargs)

    def forward(self, x_streams, emb):
        # 1. MHC Routing (Float32 Strict)
        with torch.cuda.amp.autocast(enabled=False):
            # We manually cast to float to ensure einsums and sinkhorn maps are stable.
            x_streams = x_streams.float()
            
            check_nan(x_streams, "MHCUNetBlock_input")
            B, nC, H, W = x_streams.shape
            h_res, h_pre, h_post = self.mhc_mapping(x_streams)
            x_reshaped = x_streams.reshape(B, self.n, self.in_channels, H, W)
    
            # 1. 残差流混合 (保持通道) - Float32
            res_mix = torch.einsum('bnmhw,bmchw->bnchw', h_res, x_reshaped)
            res_mix = self.skip_conv(res_mix.reshape(B, self.n * self.in_channels, H, W)).reshape(B, self.n,
                                                                                                  self.out_channels, H, W)
            check_nan(res_mix, "MHCUNetBlock_res_mix")
    
            # 2. 读出 (Readout) - Float32
            # 修正：'bnhw,bnchw->bchw' 确保通道维度 c 被保留
            f_in = torch.einsum('bnhw,bnchw->bchw', h_pre, x_reshaped)
            check_nan(f_in, "MHCUNetBlock_f_in")

        # 3. 核心计算 (Implicitly handled by AMP if enabled in loop)
        # We pass Float32 in. PyTorch autocast will cast to FP16 for Conv2d if enabled.
        # We receive output (maybe FP16), so we cast back to Float32 immediately.
        f_out = self.f_op(f_in, emb)  # f_out: [B, out_channels, H, W]

        # 4. 写入 (Write-in) - Float32
        with torch.cuda.amp.autocast(enabled=False):
            f_out = f_out.float() # Cast back to float32
            check_nan(f_out, "MHCUNetBlock_f_out")
    
            # 修正：将 f_out 分发给每个流，形状为 [B, n, out_channels, H, W]
            write_in = torch.einsum('bnhw,bchw->bnchw', h_post, f_out)
            
            final_out = (res_mix + write_in).reshape(B, self.n * self.out_channels, H, W)
            check_nan(final_out, "MHCUNetBlock_final_out")
            return final_out


# ==========================================
# 顶层 UNet
# ==========================================

@persistence.persistent_class
class HIFU_mHCDiff_UNet(torch.nn.Module):
    def __init__(self, img_resolution, in_channels, out_channels, model_channels=128, channel_mult=[1, 2, 2, 2],
                 num_blocks=4, n_stream=4, **kwargs):
        super().__init__()
        self.n_stream = n_stream
        emb_channels = model_channels * 4
        from hifu_mhc_diff.training.network_hifu import PositionalEmbedding, Linear, Conv2d, GroupNorm
        block_kwargs = dict(emb_channels=emb_channels, dropout=0.1, eps=1e-6, resample_filter=[1, 1],
                            adaptive_scale=False)

        self.map_noise = PositionalEmbedding(num_channels=model_channels)
        self.map_layer0 = Linear(model_channels, emb_channels);
        self.map_layer1 = Linear(emb_channels, emb_channels)

        self.enc = torch.nn.ModuleDict()
        self.skips_config = []
        self.enc_conv_in = Conv2d(in_channels, model_channels, kernel=3)
        self.skips_config.append(model_channels)

        cout = model_channels
        for level, mult in enumerate(channel_mult):
            res = img_resolution >> level
            if level != 0:
                self.enc[f"{res}x{res}_down"] = MultiStreamAdapter(Conv2d(cout, cout, kernel=3, down=True), n_stream)
                self.skips_config.append(cout)
            for idx in range(num_blocks):
                cin, cout = cout, model_channels * mult
                self.enc[f"{res}x{res}_block{idx}"] = MHCUNetBlock(cin, cout, n_stream, **block_kwargs)
                self.skips_config.append(cout)

        self.dec = torch.nn.ModuleDict()
        for level, mult in reversed(list(enumerate(channel_mult))):
            res = img_resolution >> level
            if level == len(channel_mult) - 1:
                self.dec[f"{res}x{res}_in0"] = MHCUNetBlock(cout, cout, n_stream, attention=True, **block_kwargs)
                self.dec[f"{res}x{res}_in1"] = MHCUNetBlock(cout, cout, n_stream, **block_kwargs)
            else:
                self.dec[f"{res}x{res}_up"] = MultiStreamAdapter(Conv2d(cout, cout, kernel=3, up=True), n_stream)

            target_out = model_channels * mult
            for idx in range(num_blocks + 1):
                skip_ch = self.skips_config.pop()
                self.dec[f"{res}x{res}_block{idx}"] = MHCUNetBlock(cout + skip_ch, target_out, n_stream, **block_kwargs)
                cout = target_out

        self.out_norm = GroupNorm(cout);
        self.out_conv = Conv2d(cout, out_channels, kernel=3)

    def forward(self, x, noise_labels, class_labels=None):
        emb = silu(self.map_layer1(silu(self.map_layer0(self.map_noise(noise_labels)))))
        skips = [];
        x = self.enc_conv_in(x)
        skips.append(x.repeat(1, self.n_stream, 1, 1))

        x = x.repeat(1, self.n_stream, 1, 1)
        for name, block in self.enc.items():
            # 统一使用 reshape 代替 view
            x = block(x) if "down" in name else block(x, emb)
            skips.append(x)

        for name, block in self.dec.items():
            if "up" in name:
                x = block(x)
            elif "in" in name:
                x = block(x, emb)
            else:
                skip = skips.pop()
                B, nC, H, W = x.shape
                # 拼接流特征，使用 reshape 确保安全
                x = torch.cat([x.reshape(B, self.n_stream, -1, H, W), skip.reshape(B, self.n_stream, -1, H, W)],
                              dim=2).reshape(B, -1, H, W)
                x = block(x, emb)

        B, nC, H, W = x.shape
        x = self.out_norm(x.reshape(B * self.n_stream, -1, H, W)).reshape(B, nC, H, W)
        return self.out_conv(silu(x).reshape(B, self.n_stream, -1, H, W).mean(dim=1))


@persistence.persistent_class
class EDMPrecond(torch.nn.Module):
    def __init__(self, img_resolution, img_channels, out_channels, sigma_data=0.5, **model_kwargs):
        super().__init__()
        self.sigma_data = sigma_data
        self.model = HIFU_mHCDiff_UNet(img_resolution=img_resolution, in_channels=img_channels,
                                       out_channels=out_channels, **model_kwargs)

    def forward(self, x, sigma, class_labels=None):
        sigma = sigma.reshape(-1, 1, 1, 1)
        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        F_x = self.model((c_in * x), (sigma.log() / 4).flatten(), class_labels=class_labels)
        return c_skip * x[:, :1] + c_out * F_x


class HIFUIntNetwork(nn.Module):
    def __init__(self, encoder_cfg, teacher_cfg):
        super().__init__()
        from hifu_mhc_diff.training.network_hifu import NAFHIFUEncoder
        self.encoder = NAFHIFUEncoder(**encoder_cfg)
        self.teacher = EDMPrecond(**teacher_cfg)

    def forward(self, x_hifu, x_t, sigma, class_labels=None):
        return self.teacher(torch.cat([x_t, self.encoder(x_hifu)], dim=1), sigma, class_labels=class_labels)
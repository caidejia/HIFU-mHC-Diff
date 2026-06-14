from typing import Optional, Tuple, Union

import torch
from torch.nn.functional import one_hot


def encode_labels(class_ids: torch.Tensor, label_dim: int) -> Optional[torch.Tensor]:
    """One-hot encode HIFU imaging-mode labels."""
    if class_ids is None:
        return None
    if label_dim:
        return one_hot(class_ids, num_classes=label_dim)
    return None


def get_sigmas_karras(n, sigma_min, sigma_max, rho=7.0, device="cpu"):
    """Karras/EDM noise schedule with a trailing zero sigma."""
    ramp = torch.linspace(0, 1, n, device=device)
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
    return torch.cat([sigmas, sigmas.new_zeros([1])])


def forward_diffusion(
    x: torch.Tensor,
    t: torch.Tensor,
    n: int = 1000,
    noise: torch.Tensor = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Add EDM noise at timestep indices used by the DMD denoising loss."""
    if noise is None:
        noise = torch.randn_like(x, device=x.device)
    sigma = get_sigmas_karras(n, sigma_min=0.002, sigma_max=80, rho=7.0, device=x.device)
    sigma_t = sigma[-(t + 1)]
    noisy_x = x + noise * sigma_t[:, None, None, None]
    return noisy_x, sigma_t


def get_fixed_generator_sigma(size: int, device: Union[str, torch.device]) -> torch.Tensor:
    """Return the fixed one-step generator sigma used by DMD-style distillation."""
    sigma = get_sigmas_karras(n=1000, sigma_min=0.002, sigma_max=80.0, device=device)[1]
    return torch.tile(sigma, (1, size))

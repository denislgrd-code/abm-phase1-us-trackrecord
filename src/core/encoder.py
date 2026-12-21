from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class TinyEncoder(nn.Module):
    """Encodeur convolutif 1D léger pré-entraîné via JEPA sur l'ABM."""

    def __init__(self, in_ch: int = 2, latent_dim: int = 16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, 24, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(24, 24, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
        )
        self.fc = nn.Linear(24 * 4, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x))


def load_encoder(
    ckpt_path: Optional[Path],
    device: torch.device,
    in_ch: int = 2,
    latent_dim: int = 16,
    seed: int = 42,
) -> TinyEncoder:
    """Charge un encodeur gelé depuis un checkpoint, ou un encodeur aléatoire si ckpt_path=None."""
    if ckpt_path is None:
        torch.manual_seed(seed)
        enc = TinyEncoder(in_ch=in_ch, latent_dim=latent_dim).to(device)
        enc.eval()
        return enc

    enc = TinyEncoder(in_ch=in_ch, latent_dim=latent_dim).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["enc_state"] if isinstance(ckpt, dict) and "enc_state" in ckpt else ckpt
    enc.load_state_dict(state)
    enc.eval()
    return enc


def load_ensemble(
    ckpt_paths: List[Path],
    device: torch.device,
    in_ch: int = 2,
    latent_dim: int = 16,
) -> List[TinyEncoder]:
    """Charge une liste d'encodeurs (ex. 5 graines JEPA V0.3)."""
    return [load_encoder(p, device, in_ch=in_ch, latent_dim=latent_dim) for p in ckpt_paths]


@torch.no_grad()
def encode_windows(
    enc: TinyEncoder,
    windows: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    """Encode un tableau numpy (N, C, L) en représentations latentes (N, latent_dim)."""
    n = len(windows)
    if n == 0:
        return np.empty((0, enc.fc.out_features), dtype=np.float32)

    out = []
    for i in range(0, n, batch_size):
        batch = torch.tensor(windows[i : i + batch_size], dtype=torch.float32, device=device)
        out.append(enc(batch).cpu().numpy())
    return np.vstack(out).astype(np.float32)


@torch.no_grad()
def encode_ensemble(
    encoders: List[TinyEncoder],
    windows: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Encode des fenêtres avec un ensemble de K encodeurs.
    Retourne :
      - mean_lat : moyenne des embeddings (N, latent_dim)
      - norm_med : médiane des normes par fenêtre (N,) pour lisser les outliers
    """
    all_lats = [encode_windows(enc, windows, device, batch_size=batch_size) for enc in encoders]
    stacked = np.stack(all_lats, axis=0)  # (K, N, D)
    mean_lat = np.mean(stacked, axis=0).astype(np.float32)
    norms = np.linalg.norm(stacked, axis=2)  # (K, N)
    norm_med = np.median(norms, axis=0).astype(np.float32)
    return mean_lat, norm_med

# FILE: models/stylegan2_loader.py
# StyleGAN2 (Phase 3) loader using NVlabs StyleGAN2-ADA-PyTorch utilities.
# - Fixes 403 issues by using supported URLs + robust URL opening
# - Loads legacy StyleGAN2 pickles via NVlabs `legacy.load_network_pkl`
# - Works on CPU or CUDA

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Tuple, Optional, List

import torch


# -----------------------------
# Third-party import helper
# -----------------------------
def _ensure_sg2ada_on_path() -> None:
    """
    Make sure we can import NVlabs stylegan2-ada-pytorch modules (dnnlib, legacy, etc.).
    Expected folder:
      third_party/stylegan2_ada_pytorch
    """
    root = Path(__file__).resolve().parents[1]  # project root (…/v3/hairstyle)
    sg2ada_dir = root / "third_party" / "stylegan2_ada_pytorch"
    if not sg2ada_dir.exists():
        raise FileNotFoundError(
            f"Missing {sg2ada_dir}. Clone NVlabs repo:\n"
            f"  git clone https://github.com/NVlabs/stylegan2-ada-pytorch {sg2ada_dir}\n"
        )

    sg2ada_dir_str = str(sg2ada_dir)
    if sg2ada_dir_str not in sys.path:
        sys.path.insert(0, sg2ada_dir_str)


def _get_network_url(resolution: str) -> str:
    """
    Pick a pretrained network URL.
    - For 256 / 512: use NVIDIA NGC API-hosted StyleGAN2 FFHQ pickles
      (commonly used in community + referenced in NVlabs issues).
    - For 1024: use StyleGAN2-ADA-PyTorch pretrained FFHQ pickle.

    Note: URLs are kept inside code (so your script stays 1-command runnable).
    """
    resolution = str(resolution)

    if resolution == "256":
        # NGC-hosted StyleGAN2 FFHQ 256 (legacy pkl, loaded via NVlabs legacy)
        return "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files/stylegan2-ffhq-256x256.pkl"
    if resolution == "512":
        return "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files/stylegan2-ffhq-512x512.pkl"
    if resolution == "1024":
        # Official StyleGAN2-ADA-PyTorch pretrained FFHQ network
        return "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/ffhq.pkl"

    # Default safe option
    return "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files/stylegan2-ffhq-256x256.pkl"


def load_stylegan2(resolution: str = "256", device: str = "cuda") -> Tuple[torch.nn.Module, int]:
    """
    Load a pretrained StyleGAN2 generator (G_ema).

    Returns:
      (G, img_resolution)
    """
    _ensure_sg2ada_on_path()
    import dnnlib  # type: ignore
    import legacy  # type: ignore

    # prefer local cache folder in your project
    root = Path(__file__).resolve().parents[1]
    cache_dir = root / "pretrained_weights"
    cache_dir.mkdir(parents=True, exist_ok=True)

    network_pkl = _get_network_url(resolution)

    print("Downloading/loading StyleGAN2 weights...")
    print(f"Network: {network_pkl}")

    try:
        # open_url caches downloads; works for URLs and local paths
        with dnnlib.util.open_url(network_pkl, cache_dir=str(cache_dir)) as f:
            net = legacy.load_network_pkl(f)
        G = net["G_ema"].to(device)
        G.eval()

        # Determine resolution from the network if available
        img_res = int(getattr(G, "img_resolution", int(resolution) if resolution.isdigit() else 256))

        print(f"✓ Model loaded on {device} ({img_res}x{img_res})")
        return G, img_res
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        raise


def _make_c(G: torch.nn.Module, batch: int, device: str) -> Optional[torch.Tensor]:
    c_dim = int(getattr(G, "c_dim", 0))
    if c_dim <= 0:
        return None
    return torch.zeros([batch, c_dim], device=device)


def generate_faces(
    generator: torch.nn.Module,
    resolution: int = 256,
    num_faces: int = 3,
    seed: Optional[int] = None,
    truncation: float = 0.7,
    device: str = "cuda",
) -> List["PIL.Image.Image"]:
    from PIL import Image
    import numpy as np

    if seed is not None:
        torch.manual_seed(seed)

    faces: List[Image.Image] = []
    print(f"Generating {num_faces} faces ({resolution}x{resolution})...")

    z_dim = int(getattr(generator, "z_dim", 512))

    with torch.no_grad():
        for i in range(num_faces):
            z = torch.randn([1, z_dim], device=device)
            c = _make_c(generator, batch=1, device=device)

            # NVlabs generator expects (z, c, ...)
            img = generator(z, c, truncation_psi=truncation, noise_mode="const")

            # NCHW [-1,1] -> HWC uint8
            img = img[0].detach().cpu()
            img = (img.permute(1, 2, 0).numpy() * 127.5 + 127.5).clip(0, 255).astype(np.uint8)

            faces.append(Image.fromarray(img))
            print(f"  ✓ Generated {i+1}/{num_faces}")

    return faces


def generate_face_with_seed(
    generator: torch.nn.Module,
    resolution: int = 256,
    seed: int = 42,
    truncation: float = 0.7,
    device: str = "cuda",
) -> "PIL.Image.Image":
    from PIL import Image
    import numpy as np

    torch.manual_seed(seed)

    z_dim = int(getattr(generator, "z_dim", 512))
    with torch.no_grad():
        z = torch.randn([1, z_dim], device=device)
        c = _make_c(generator, batch=1, device=device)

        img = generator(z, c, truncation_psi=truncation, noise_mode="const")
        img = img[0].detach().cpu()
        img = (img.permute(1, 2, 0).numpy() * 127.5 + 127.5).clip(0, 255).astype(np.uint8)

    return Image.fromarray(img)

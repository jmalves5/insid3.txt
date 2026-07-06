"""
PoC: DINOv3 <-> text alignment via the official dino.txt checkpoint.

Unlike the original "dino.txt" paper (which aligned DINOv2), Meta shipped a
native text-aligned variant for DINOv3 directly in the dinov3 repo:
dinov3.hub.dinotxt.dinov3_vitl16_dinotxt_tet1280d20h24l(). It loads a frozen
ViT-L/16 DINOv3 backbone + two trainable adapter blocks + a text transformer,
trained with a LiT-style contrastive objective (vision frozen, text trained).
Weights and the BPE vocab are auto-downloaded from Meta's CDN on first run,
so this needs outbound network access from the compute node.

The model's embedding space is split into two halves along the feature dim:
  - first half  -> aligned to the global [CLS] image embedding
  - second half -> aligned to per-patch image embeddings
This script demonstrates the second half: a per-patch text-similarity
heatmap (the building block reused by insid3_text_seg.py).

Expected folder layout:
  insid3.txt/
    dinov3/      <- git clone https://github.com/facebookresearch/dinov3
    images/
    dinotxt_poc.py
"""

import os
import sys
import glob

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

BASE_DIR  = "/home/create.aau.dk/az66ep/workspace/insid3.txt"
REPO_DIR  = os.path.join(BASE_DIR, "dinov3")
IMAGE_DIR = os.path.join(BASE_DIR, "images")
OUT_DIR   = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

PATCH_SIZE = 16
RESOLUTION = 512    # both dims, must be a multiple of PATCH_SIZE
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

# Per-image text queries for the per-patch heatmap demo.
PATCH_QUERIES = ["car", "wheel", "horse", "ear", "eye", "roof", "window"]

# DINOv3 weights are gated behind https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/
# The acceptance e-mail contains URLs for every backbone and adapter at once.
# Fill these in with either the signed URLs from that e-mail, or local paths
# after `wget`-ing the files -- the default (unsigned) public CDN path 403s.
BACKBONE_WEIGHTS = os.path.join(BASE_DIR, "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth")
DINOTXT_WEIGHTS  = os.path.join(BASE_DIR, "dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth")

sys.path.insert(0, REPO_DIR)
from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l  # noqa: E402
from dinov3.data.transforms import make_classification_eval_transform  # noqa: E402

print("Loading dinotxt (DINOv3 ViT-L/16 + text transformer) ...")
model, tokenizer = dinov3_vitl16_dinotxt_tet1280d20h24l(
    weights=DINOTXT_WEIGHTS, backbone_weights=BACKBONE_WEIGHTS
)
model = model.to(DEVICE).eval()
EMBED_DIM = model.model_config.embed_dim    # 2048: first half CLS-aligned, second half patch-aligned
HALF = EMBED_DIM // 2
print(f"Loaded. embed_dim={EMBED_DIM} (CLS-aligned dims=0:{HALF}, patch-aligned dims={HALF}:{EMBED_DIM})")

print("Loading AnyUp ...")
upsampler = torch.hub.load(
    "wimmerth/anyup", "anyup_multi_backbone", use_natten=True
).to(DEVICE).eval()

image_preprocess = make_classification_eval_transform(resize_size=RESOLUTION, crop_size=RESOLUTION)


def encode_texts(texts: list[str]) -> torch.Tensor:
    """Tokenize + encode a list of strings -> [N, EMBED_DIM], L2-normalized."""
    tokens = tokenizer.tokenize(texts).to(DEVICE)
    with torch.inference_mode():
        feats = model.encode_text(tokens)
    return F.normalize(feats.float(), dim=-1)


def patch_grid_hw(tensor: torch.Tensor) -> tuple[int, int]:
    """Patch grid size for a [3, H, W] image tensor (works for non-square images)."""
    _, H, W = tensor.shape
    return H // PATCH_SIZE, W // PATCH_SIZE


def upsample_patch_tokens(img_norm: torch.Tensor, patch_tokens: torch.Tensor) -> torch.Tensor:
    """
    Feature-aware upsampling of low-res patch tokens to full pixel resolution
    via AnyUp, guided by the actual image (not naive bicubic/nearest).

    img_norm:     [3, H, W] normalized image tensor
    patch_tokens: [Hp, Wp, D] low-res patch tokens
    Returns:      [H, W, D] full-resolution features
    """
    D = patch_tokens.shape[-1]
    lr = patch_tokens.permute(2, 0, 1).unsqueeze(0).to(DEVICE)   # [1, D, Hp, Wp]
    with torch.inference_mode():
        hr = upsampler(img_norm.unsqueeze(0).to(DEVICE), lr)      # [1, D, H, W]
    return hr.squeeze(0).permute(1, 2, 0)   # [H, W, D]


# ── main ───────────────────────────────────────────────────────────────────────
exts  = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
files = sorted(p for e in exts for p in glob.glob(os.path.join(IMAGE_DIR, e)))
if not files:
    raise FileNotFoundError(f"No images in {IMAGE_DIR}")
print(f"Found {len(files)} image(s): {[os.path.basename(f) for f in files]}")

# ── per-patch text-similarity heatmaps (patch-aligned half of the space) ───────
query_feats = encode_texts(PATCH_QUERIES)[:, HALF:]   # [Q, HALF] -- patch-aligned half only

print("\n=== Per-patch text-similarity heatmaps ===")
N, Q = len(files), len(PATCH_QUERIES)
fig, axes = plt.subplots(N, Q + 1, figsize=(3 * (Q + 1), 3 * N),
                         gridspec_kw={"wspace": 0.05, "hspace": 0.15})
if N == 1:
    axes = axes[np.newaxis, :]

for i, fpath in enumerate(files):
    img_pil = Image.open(fpath).convert("RGB")
    img_t   = image_preprocess(img_pil)                  # [3, H, W], multiple of PATCH_SIZE
    Hp, Wp  = patch_grid_hw(img_t)

    with torch.inference_mode():
        _, patch_tokens, _ = model.encode_image_with_patch_tokens(img_t.unsqueeze(0).to(DEVICE))
    patch_tokens = patch_tokens.float().squeeze(0).reshape(Hp, Wp, -1)         # [Hp, Wp, HALF]
    patch_tokens = upsample_patch_tokens(img_t, patch_tokens)                   # [H, W, HALF]
    patch_tokens = F.normalize(patch_tokens, dim=-1).permute(2, 0, 1)          # [HALF, H, W]

    sim_maps = torch.einsum("dhw,qd->qhw", patch_tokens, query_feats).cpu().numpy()  # [Q, H, W]
    row_vmin, row_vmax = sim_maps.min(), sim_maps.max()   # shared scale so queries are comparable within this row

    axes[i, 0].imshow(img_pil.resize((Wp * PATCH_SIZE, Hp * PATCH_SIZE)))
    axes[i, 0].set_title(os.path.basename(fpath), fontsize=8)
    axes[i, 0].axis("off")

    for q, query in enumerate(PATCH_QUERIES):
        axes[i, q + 1].imshow(sim_maps[q], cmap="inferno", vmin=row_vmin, vmax=row_vmax)
        axes[i, q + 1].set_title(f"'{query}'", fontsize=8)
        axes[i, q + 1].axis("off")

fig.suptitle("DINOv3 ViT-L/16 dino.txt -- per-patch text similarity", fontsize=11, y=1.01)
out_path = os.path.join(OUT_DIR, "dinotxt_patch_similarity.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved -> {out_path}")

"""
INSID3-style in-context segmentation, but referenced by TEXT instead of an
annotated image region.

Original INSID3 (https://github.com/visinf/INSID3): given a reference image
+ mask, cluster the target image's DINOv3 patch features (after removing a
training-free positional bias), then match reference <-> target via feature
similarity to find corresponding regions.

Here there is no reference image -- there's a text string. The bridge is the
dino.txt-aligned DINOv3 (see dinotxt_poc.py): its patch tokens already live
in the same space as the text encoder's patch-aligned embedding, so instead
of "which patches match the reference region", we ask "which patches match
the text". Concretely:

  1. Extract low-res DINOv3 patch tokens (1 per 16x16 patch), then upsample
     to full pixel resolution with AnyUp (feature-aware, not bicubic) -- same
     upsampler dino_pca_viz.py uses. Without this, the heatmap and cluster
     masks below are blocky 16-pixel squares instead of following actual
     object edges.
  2. Cluster the (debiased) full-resolution tokens, unsupervised -- identical
     positional-debiasing trick as dino_pca_viz.py (SVD subspace estimated
     from a noise image), but using dinotxt's patch tokens so the clustering
     happens in the same space the text will be scored against. This is done
     ONCE per image, across multiple granularities (a sweep over n_clusters),
     since clustering itself doesn't depend on the text query.
  3. Encode each text query -> patch-aligned embedding.
  4. For each query, score EVERY cluster from EVERY granularity in the sweep
     by cosine similarity between the cluster's mean feature and the text
     embedding. Take the best-scoring (granularity, cluster) pair.

Sweeping granularities instead of fixing one n_clusters matters because the
"right" segment size depends on the query: "horse" wants a coarse cut,
"eye" wants a fine one. A single fixed n_clusters can only get one of these
right.

Caveat (same one flagged in conversation before writing this): clustering
quality is still set by the image alone, independent of the query -- if the
queried concept was never a coherent cluster at ANY granularity, no amount
of good text scoring recovers it. The per-pixel similarity heatmap (also
computed below) is the fallback baseline for exactly that failure mode.

Expected folder layout:
  insid3.txt/
    dinov3/      <- git clone https://github.com/facebookresearch/dinov3
    images/
    insid3_text_seg.py
"""

import os
import sys
import glob

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering

BASE_DIR  = "/home/create.aau.dk/az66ep/workspace/insid3.txt"
REPO_DIR  = os.path.join(BASE_DIR, "dinov3")
IMAGE_DIR = os.path.join(BASE_DIR, "images")
OUT_DIR   = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

PATCH_SIZE       = 16
RESOLUTION       = 512    # both dims fed to DINOv3, multiple of PATCH_SIZE
SVD_COMPONENTS   = 500    # positional subspace rank to remove. Verified INSID3 default
                           # (models/insid3.py, opts.py --svd-comps), tuned for their
                           # default ViT-L backbone -- matches our dinotxt patch-aligned
                           # space's dim (1024) directly, no scaling needed.
CLUSTER_GRID     = 16     # downsample to this x this grid before clustering (tractability)
K_SWEEP          = range(2, 13)   # candidate cluster counts searched per image
DEVICE           = "cuda" if torch.cuda.is_available() else "cpu"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# Every query is tested against every image (same pattern as PATCH_QUERIES
# in dinotxt_poc.py) -- clustering itself doesn't depend on the query, only
# the scoring step does, so this is cheap to broaden.
QUERIES = ["car", "wheel", "horse", "ear", "eye", "roof", "window"]

sys.path.insert(0, REPO_DIR)
from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l  # noqa: E402

# DINOv3 weights are gated -- see dinotxt_poc.py for how to obtain these.
BACKBONE_WEIGHTS = os.path.join(BASE_DIR, "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth")
DINOTXT_WEIGHTS  = os.path.join(BASE_DIR, "dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth")

print("Loading dinotxt (DINOv3 ViT-L/16 + text transformer) ...")
model, tokenizer = dinov3_vitl16_dinotxt_tet1280d20h24l(
    weights=DINOTXT_WEIGHTS, backbone_weights=BACKBONE_WEIGHTS
)
model = model.to(DEVICE).eval()
EMBED_DIM = model.model_config.embed_dim
HALF = EMBED_DIM // 2

print("Loading AnyUp ...")
upsampler = torch.hub.load(
    "wimmerth/anyup", "anyup_multi_backbone", use_natten=True
).to(DEVICE).eval()


# ── helpers ────────────────────────────────────────────────────────────────────
def resize_to_patch_grid(img: Image.Image, size: int) -> torch.Tensor:
    """Resize to size x size (both multiples of PATCH_SIZE) and ImageNet-normalize."""
    t = TF.to_tensor(TF.resize(img.convert("RGB"), (size, size)))
    return TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)


def encode_text_query(text: str) -> np.ndarray:
    """Patch-aligned text embedding, L2-normalized, as a numpy [HALF] vector."""
    tokens = tokenizer.tokenize([text]).to(DEVICE)
    with torch.inference_mode():
        feats = model.encode_text(tokens).float()[:, HALF:]
    feats = F.normalize(feats, dim=-1)
    return feats.squeeze(0).cpu().numpy()


def get_patch_tokens(img_norm: torch.Tensor) -> torch.Tensor:
    """img_norm: [3, H, W] normalized -> patch tokens [Hp, Wp, D] (patch-aligned space)."""
    Hp, Wp = img_norm.shape[1] // PATCH_SIZE, img_norm.shape[2] // PATCH_SIZE
    with torch.inference_mode():
        _, patch_tokens, _ = model.encode_image_with_patch_tokens(img_norm.unsqueeze(0).to(DEVICE))
    return patch_tokens.float().squeeze(0).reshape(Hp, Wp, -1)   # [Hp, Wp, D]


def upsample_patch_tokens(img_norm: torch.Tensor, patch_tokens: torch.Tensor) -> torch.Tensor:
    """
    Feature-aware upsampling of low-res patch tokens to full pixel resolution
    via AnyUp, guided by the actual image (not naive bicubic).

    img_norm:     [3, H, W] normalized image tensor
    patch_tokens: [Hp, Wp, D] low-res patch tokens
    Returns:      [H, W, D] full-resolution features
    """
    D = patch_tokens.shape[-1]
    lr = patch_tokens.permute(2, 0, 1).unsqueeze(0).to(DEVICE)   # [1, D, Hp, Wp]
    with torch.inference_mode():
        hr = upsampler(img_norm.unsqueeze(0).to(DEVICE), lr)      # [1, D, H, W]
    return hr.squeeze(0).permute(1, 2, 0)   # [H, W, D]


def compute_positional_basis(H: int, W: int, n_components: int) -> torch.Tensor:
    """
    Top singular vectors of patch tokens from an all-zero probe image -- the
    positional subspace. Matches INSID3's _build_positional_basis: a fixed,
    content-free zero probe (not random noise) makes this reproducible run
    to run, and features are mean-centered across patches before SVD
    (standard PCA preprocessing) so the top component isn't just the probe's
    average feature direction.
    """
    noise = torch.zeros(3, H, W, device=DEVICE)
    noise = TF.normalize(noise, IMAGENET_MEAN, IMAGENET_STD)
    tokens = get_patch_tokens(noise)             # [Hp, Wp, D]
    feats = tokens.reshape(-1, tokens.shape[-1])  # [Hp*Wp, D]
    feats = feats - feats.mean(dim=0, keepdim=True)   # center before SVD
    _, _, Vh = torch.linalg.svd(feats, full_matrices=False)
    return Vh[:n_components]   # [n_components, D]


def debias(tokens: torch.Tensor, Vh: torch.Tensor) -> torch.Tensor:
    """tokens: [Hp, Wp, D] -> project out the positional subspace Vh: [k, D]."""
    Hp, Wp, D = tokens.shape
    flat = tokens.reshape(-1, D)
    flat = flat - (flat @ Vh.T) @ Vh
    return flat.reshape(Hp, Wp, D)


def cluster_sweep(tokens: torch.Tensor, k_values) -> dict:
    """
    Cluster the (downsampled) tokens at every granularity in k_values, ONCE,
    independent of any text query -- only score_against_text() below varies
    per query, so this is computed once per image and reused for every query.

    tokens: [Hp, Wp, D] debiased tokens (any resolution -- downsampled below)
    """
    Hp, Wp, D = tokens.shape
    hp, wp = min(Hp, CLUSTER_GRID), min(Wp, CLUSTER_GRID)

    small = F.interpolate(
        tokens.permute(2, 0, 1).unsqueeze(0), size=(hp, wp), mode="bilinear", align_corners=False
    ).squeeze(0).permute(1, 2, 0).reshape(-1, D).cpu().numpy()   # [hp*wp, D]

    labels_per_k = {
        k: AgglomerativeClustering(n_clusters=k).fit_predict(small)
        for k in k_values if k < small.shape[0]
    }
    return {"small": small, "labels_per_k": labels_per_k, "hp": hp, "wp": wp, "Hp": Hp, "Wp": Wp}


def score_against_text(sweep: dict, text_feat: np.ndarray) -> dict:
    """
    Score every cluster at every granularity from a precomputed cluster_sweep
    against text_feat, return the single best-matching (k, cluster) as a mask.

    Returns dict with: score, k, mask (bool [Hp, Wp], full resolution)
    """
    small = sweep["small"]
    best = {"score": -np.inf}
    for k, labels in sweep["labels_per_k"].items():
        for c in range(k):
            member = labels == c
            if not member.any():
                continue
            mean_feat = small[member].mean(axis=0)
            mean_feat = mean_feat / (np.linalg.norm(mean_feat) + 1e-8)
            score = float(mean_feat @ text_feat)
            if score > best["score"]:
                best = {"score": score, "k": k, "labels_small": labels, "cluster": c}

    label_map = torch.from_numpy((best["labels_small"] == best["cluster"]).astype(np.float32))
    label_map = label_map.reshape(1, 1, sweep["hp"], sweep["wp"])
    mask = F.interpolate(label_map, size=(sweep["Hp"], sweep["Wp"]), mode="nearest").squeeze().bool().numpy()
    best["mask"] = mask
    return best


# ── main ───────────────────────────────────────────────────────────────────────
exts  = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
files = sorted(p for e in exts for p in glob.glob(os.path.join(IMAGE_DIR, e)))
if not files:
    raise FileNotFoundError(f"No images in {IMAGE_DIR}")
print(f"Found {len(files)} image(s): {[os.path.basename(f) for f in files]}")

print(f"Estimating positional basis (top {SVD_COMPONENTS} SVD components from noise) ...")
pos_basis = compute_positional_basis(RESOLUTION, RESOLUTION, SVD_COMPONENTS)

query_feats = {q: encode_text_query(q) for q in QUERIES}

N, Q = len(files), len(QUERIES)
fig, axes = plt.subplots(N, Q + 1, figsize=(3 * (Q + 1), 3.3 * N),
                         gridspec_kw={"wspace": 0.05, "hspace": 0.25})
if N == 1:
    axes = axes[np.newaxis, :]

for i, fpath in enumerate(files):
    fname = os.path.basename(fpath)
    print(f"\n  {fname}:")

    img_pil  = Image.open(fpath).convert("RGB")
    img_norm = resize_to_patch_grid(img_pil, RESOLUTION)         # [3, RESOLUTION, RESOLUTION]

    patch_tokens = get_patch_tokens(img_norm)                    # [Hp, Wp, D] low-res
    patch_tokens = upsample_patch_tokens(img_norm, patch_tokens)  # [RESOLUTION, RESOLUTION, D]
    patch_tokens = debias(patch_tokens, pos_basis)                # [RESOLUTION, RESOLUTION, D]

    sweep = cluster_sweep(patch_tokens, K_SWEEP)   # once per image, reused below

    display_img = img_pil.resize((RESOLUTION, RESOLUTION))
    axes[i, 0].imshow(display_img)
    axes[i, 0].set_title(fname, fontsize=8)
    axes[i, 0].axis("off")

    for q, query in enumerate(QUERIES):
        result = score_against_text(sweep, query_feats[query])
        print(f"    '{query}': k={result['k']} clusters, cosine sim={result['score']:.3f}")

        overlay = np.array(display_img).astype(np.float32) / 255.0
        overlay[~result["mask"]] *= 0.25   # mask is already at full pixel resolution
        axes[i, q + 1].imshow(overlay)
        axes[i, q + 1].set_title(f"'{query}'\nk={result['k']}, sim={result['score']:.2f}", fontsize=8)
        axes[i, q + 1].axis("off")

fig.suptitle("Text-referenced in-context segmentation (dino.txt + INSID3-style clustering)",
             fontsize=11, y=1.01)
out_path = os.path.join(OUT_DIR, "insid3_text_seg.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved -> {out_path}")

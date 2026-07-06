# insid3.txt

DINOv3-based text-referenced image segmentation experiments on the AAU AI Cloud (Slurm + Singularity).

Two proof-of-concept scripts explore Meta's `dino.txt`-aligned DINOv3 (a frozen ViT-L/16 DINOv3 backbone + trainable adapters + text transformer, LiT-style contrastive training) and combine it with an INSID3-style clustering approach, but driven by a text query instead of a reference image + mask.

## Contents

- `dinotxt_poc.py` — PoC for DINOv3 <-> text alignment via the official dino.txt checkpoint. Demonstrates per-patch text-similarity heatmaps (patch-aligned half of the embedding space), upsampled to full pixel resolution with [AnyUp](https://github.com/wimmerth/anyup) for feature-aware (non-blocky) maps.
- `insid3_text_seg.py` — Text-referenced in-context segmentation. Reuses [INSID3](https://github.com/visinf/INSID3)'s positional-debiasing and cosine-distance-threshold clustering (`tau`, `n_clusters=None`) as-is, but replaces its reference-image + mask matching step with scoring each resulting cluster against a dino.txt text embedding, taking the single best-scoring cluster as the mask.
- `dinov3/` — vendored clone of [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) (git-ignored, not committed here).
- `images/` — sample input images (`car.jpeg`, `horse.jpeg`, `horse_face.jpeg`, `house.jpg`).
- `outputs/` — generated figures (`dinotxt_patch_similarity.png`, `insid3_text_seg.png`), git-ignored.
- `launch_scripts/` — Slurm launch scripts:
  - `build_image.sh` — builds the Singularity container from `pytorch22.04.def` (`--fakeroot`, `08:00:00` on `a256-t4-02`).
  - `launch_dinotxt_poc.sh` — runs `dinotxt_poc.py` in the container on GPU (`a768-l40s-06`).
  - `launch_insid3_text_seg.sh` — runs `insid3_text_seg.py` in the container on GPU (`a768-l40s-06`).
- `pytorch22.04.def` / `pytorch22.04.sif` — Singularity definition/image: Ubuntu 22.04 + PyTorch 2.5.1/cu121 + torchvision/torchaudio, plus opencv, transformers, xformers, accelerate, diffusers, peft, matplotlib, wandb, timm, scikit-learn, etc.

## Theory & implementation

### dino.txt: a split embedding space

Meta's `dino.txt` variant takes the frozen DINOv3 ViT-L/16 backbone, adds two trainable adapter blocks on top of it, and trains a text transformer against the adapted vision features with a LiT-style contrastive objective (vision stays frozen; only the adapters + text tower learn). The result is a single 2048-d joint embedding space, split down the middle by construction:

- **dims `0:1024`** — aligned to the global `[CLS]` image embedding (whole-image <-> caption similarity).
- **dims `1024:2048`** — aligned to per-patch image embeddings (text <-> local-region similarity).

Both halves are populated in the *text* embedding, but the image side never hands you a 2048-d vector to slice — which of the two image-encoder methods you call already determines which half you're working with:

- `model.encode_text(text)` → **one 2048-d vector per string.** Dims `0:1024` are only meaningful compared against a CLS embedding; dims `1024:2048` are only meaningful compared against patch embeddings. Every text query produces this single full-length vector.
- `model.encode_image(img)` → **one 2048-d vector per image** (the CLS embedding), for whole-image <-> caption similarity. Neither script here uses this method — both only need the patch-aligned half, described next.
- `model.encode_image_with_patch_tokens(img)` → **a grid of vectors, one per spatial patch** (e.g. 32x32 vectors for a 512x512 image at patch size 16), and each of those vectors is *natively* only `1024`-d (`HALF`) — the patch head was never built to emit 2048 dims per patch.

In `dinotxt_poc.py` ([dinotxt_poc.py:138](dinotxt_poc.py#L138), [153-158](dinotxt_poc.py#L153-L158)) and `insid3_text_seg.py` ([insid3_text_seg.py:114-120](insid3_text_seg.py#L114-L120)), the 1024-d patch grid can't be dotted against a 2048-d text vector, so the *text* vector is sliced down to its patch-aligned half — `encode_texts(...)[:, HALF:]` → `[Q, HALF]` (or `[:, HALF:]` on a single query's embedding). In `dinotxt_poc.py` that's then contracted against the `[HALF, H, W]` patch grid via `torch.einsum("dhw,qd->qhw", patch_tokens, query_feats)`, giving one similarity scalar per `(query, pixel)` — a full heatmap per text query.

The takeaway: slicing only ever happens on the text side, once, to match the image side's native dimensionality. The image side is never itself sliced — it's a grid of native 1024-d patch vectors here, since neither script needs the whole-image CLS path.

### Feature-aware upsampling (AnyUp)

DINOv3's patch tokens are coarse — one vector per 16x16 pixel patch, e.g. a 32x32 grid for a 512x512 input. Naive bicubic/nearest upsampling of that grid back to pixel resolution gives blocky artifacts that don't respect object edges. Both scripts instead upsample with [AnyUp](https://github.com/wimmerth/anyup) (`torch.hub.load("wimmerth/anyup", "anyup_multi_backbone")`), which upsamples low-res features guided by the actual image content, so the resulting per-pixel features follow real edges rather than the 16-pixel patch grid.

### Positional debiasing (INSID3-style, `insid3_text_seg.py` only)

ViT patch tokens carry a positional bias baked in by the architecture (e.g. from position embeddings / attention patterns), independent of image content — this biases naive clustering toward spatial position rather than semantics. `insid3_text_seg.py` removes it the way [INSID3](https://github.com/visinf/INSID3) does:

1. Feed an all-zero (content-free) probe image through the backbone to get patch tokens that reflect *only* positional bias, not content.
2. Mean-center those tokens and take the SVD; the top `SVD_COMPONENTS` (500) right-singular vectors span the "positional subspace" (`compute_positional_basis`). 500 matches INSID3's own default and happens to equal the dinotxt patch-aligned space's dimensionality (1024) at half-scale — no rescaling needed between the two setups.
3. For every real image, project each patch token onto that subspace and subtract it out (`debias`), leaving features that vary mostly with content rather than position.

### Clustering (INSID3's own mechanism) + text scoring

With debiased, full-resolution patch features in hand, `insid3_text_seg.py` does unsupervised segmentation and only then brings in the text query:

1. **Cluster once per image, independent of query** (`cluster_image`): downsample the debiased feature map to a `16x16` grid for tractability (agglomerative clustering with a precomputed distance matrix is quadratic in point count, so 256 points is the tractable regime, not 262,144 pixels), then run the *same* clustering INSID3 itself uses (`utils/clustering.py`'s `agglomerative_clustering`): cosine-distance agglomerative clustering with `n_clusters=None` and a fixed `distance_threshold = 1 - tau`. The number of resulting clusters `K` is therefore whatever the threshold produces for that particular image — not chosen ahead of time, and not swept. This is the expensive step, so it's computed once and reused for every text query on that image.
2. **Score against text, per query** (`score_against_text`): for a given query's patch-aligned text embedding, compute the mean feature of every one of the `K` clusters, cosine-similarity it against the text embedding, and keep the single best-scoring cluster as the segmentation mask.

This differs from real INSID3's own selection step, which is more involved: INSID3 first restricts candidates via forward/backward matching against a *reference mask*, picks a seed cluster by similarity to the reference prototype, then merges in additional clusters whose combined (cross-similarity x intra-similarity x area-weight) score exceeds a `merge_threshold` — so its final mask can be a union of several clusters. `insid3_text_seg.py` has no reference mask to drive that localization/merging step, so it substitutes a simpler rule: single best-scoring cluster, unmerged. The clustering algorithm itself (the `tau`-threshold step) is otherwise an unmodified reuse of INSID3's.

### Why dino.txt bridges INSID3 to text queries

Original INSID3 matches a *reference image + mask* to a target image by comparing DINOv3 patch features directly. There's no text involved because plain DINOv3 patch features aren't aligned to any language space. Swapping in dino.txt's patch-aligned half fixes exactly that: those patch tokens already live in the same embedding space as the text encoder's patch-aligned output, so "does this cluster match the reference region" becomes "does this cluster match the text" — same similarity-scoring machinery, just with a text embedding standing in for the reference-image embedding.

## Setup

1. Clone DINOv3 into `dinov3/`:
   ```bash
   git clone https://github.com/facebookresearch/dinov3
   ```
2. Get DINOv3 weights (gated — request access at the [DINOv3 downloads page](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/); the acceptance e-mail has signed URLs for every backbone/adapter). Place at the repo root:
   - `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` (backbone)
   - `dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth` (dino.txt vision head + text encoder)
3. Set up the Python environment, using **either** of the following (they're alternatives, not additive):
   - **Singularity container** (used by the launch scripts as-is): build it with
     ```bash
     sbatch launch_scripts/build_image.sh
     ```
     `ftfy`/`regex` (tokenizer deps, not in the container's package list) are auto-installed to user site at launch time by the Slurm scripts if missing.
   - **Bare venv/conda**, if not running through Singularity:
     ```bash
     pip install -r requirements.txt
     ```
4. Drop input images into `images/`.

Both scripts auto-download the AnyUp upsampler weights and the dino.txt BPE vocab on first run, so the compute node needs outbound network access.

## Running

```bash
sbatch launch_scripts/launch_dinotxt_poc.sh
sbatch launch_scripts/launch_insid3_text_seg.sh
```

Edit `PATCH_QUERIES` (in `dinotxt_poc.py`) or `QUERIES` (in `insid3_text_seg.py`) to match whatever images you drop in `images/`. Outputs are written to `outputs/`.

## Notes

- Both scripts hardcode `BASE_DIR = "/home/create.aau.dk/az66ep/workspace/insid3.txt"` — update if relocating.
- `SVD_COMPONENTS = 500` in `insid3_text_seg.py` matches INSID3's default (`models/insid3.py`, `opts.py --svd-comps`) and the dinotxt patch-aligned space's dimensionality (1024), so no scaling is needed.
- `TAU = 0.6` in `insid3_text_seg.py` matches INSID3's own clustering default (`models/insid3.py`, `opts.py --tau`).
- Known limitation: clustering quality in `insid3_text_seg.py` depends only on the image and `tau`, not the query — if a queried concept was never split into its own cluster at that threshold, no amount of good text scoring recovers it.

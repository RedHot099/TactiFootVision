# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "numpy==2.1.1",
#   "scipy==1.16.2",
#   "scikit-learn==1.5.2",
#   "pandas==2.3.3",
#   "torch==2.6.0",
#   "torchvision==0.21.0",
#   "transformers==4.57.0",
#   "opencv-python==4.12.0.88",
#   "umap-learn==0.5.7",
#   "numba==0.62.1",
#   "pynndescent==0.5.13",
#   "pillow",
#   "tqdm",
#   "pyyaml",
#   "pyarrow",
#   "hydra-core>=1.3.2",
#   "iopath>=0.1.10",
# ]
# ///
"""Clean-room PyTorch 2.6 reproduction of Koshkina et al. (CVPRW 2021) on SoccerNet-Tracking.

Implements the unsupervised contrastive embedding network (ContrastNN), 8-bin adaptive RGB
histogram baseline, per-clip d^4 soft-clustering triplet mining, full-clip and n_burn
evaluation, common_crops SAM2 alignment, goalkeeper error audit, and post-review K1..K6
statistics for the MDPI Electronics revision.

No upstream source files from mkoshkina/teamId (CC BY-NC 3.0) are copied here.
"""

from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_var] = "1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import importlib.metadata as metadata  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import platform  # noqa: E402
import random  # noqa: E402
import resource  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_FROZEN = HERE / "koshkina_frozen.json"
DEFAULT_FEATURES_JOB = Path(
    "/home/kuba/tactifoot-jobs/1122-184301-2997d59/out/features"
)
DEFAULT_HOCKEY_WEIGHTS = Path(
    "/home/kuba/projects/tactifoot_vision/models/koshkina_hockey/embedding.pth"
)
_TACTIFOOT_RESEARCH_DIR: Path | None = None


def resolve_tactifoot_research(explicit: Path | None = None) -> Path:
    """Locate TactiFootVision's research/team_classification_electronics directory."""
    global _TACTIFOOT_RESEARCH_DIR
    if explicit is not None:
        _TACTIFOOT_RESEARCH_DIR = explicit.resolve()
        return _TACTIFOOT_RESEARCH_DIR
    if _TACTIFOOT_RESEARCH_DIR is not None:
        return _TACTIFOOT_RESEARCH_DIR
    candidates = [
        Path.cwd() / "research" / "team_classification_electronics",
        Path(
            "/home/kuba/projects/tactifoot_vision/research/team_classification_electronics"
        ),
        Path(
            "/home/t3/repos/tactifoot_vision/research/team_classification_electronics"
        ),
    ]
    env_override = os.environ.get("TACTIFOOT_RESEARCH_DIR")
    if env_override:
        candidates.insert(0, Path(env_override))
    for cand in candidates:
        if (cand / "analysis.py").is_file():
            _TACTIFOOT_RESEARCH_DIR = cand.resolve()
            return _TACTIFOOT_RESEARCH_DIR
    raise FileNotFoundError(
        "Could not locate TactiFootVision research/team_classification_electronics; "
        "pass --tactifoot-research or set TACTIFOOT_RESEARCH_DIR"
    )


IMAGE_SIZE = (
    64,
    128,
)  # OpenCV (width, height) matching Linear(64 * 16 * 8 = 8192, 2048)
CONF_THRESHOLD = 0.9
SOFT_WEIGHT_EPS = 1e-12
NBURN_GRID = (1, 5, 10, 25, 50)
TAIL_START_RAW_FRAME = 251  # 51st sampled frame of 1, 6, ..., 746
KMEANS_SEEDS = (0, 1, 2, 3, 4)


# ---------------------------------------------------------------------------
# Clean-room core components (unit-tested and locally parity-checked)
# ---------------------------------------------------------------------------


class ContrastNN(nn.Module):
    """3-conv + 2-FC contrastive embedding network (18.89M params, 1024-dim output)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.l1 = nn.Linear(8192, 2048)
        self.l2 = nn.Linear(2048, 1024)
        self.leakyReLU = nn.LeakyReLU(0.1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.leakyReLU(self.conv1(x)))
        x = self.pool(self.leakyReLU(self.conv2(x)))
        x = self.pool(self.leakyReLU(self.conv3(x)))
        x = x.reshape(x.size(0), -1)
        x = self.leakyReLU(self.l1(x))
        x = self.leakyReLU(self.l2(x))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def preprocess_crop(
    crop: np.ndarray, image_size: tuple[int, int] = IMAGE_SIZE
) -> np.ndarray:
    """Resize BGR crop to (64, 128) and apply global per-crop affine min-max normalization."""
    resized = cv2.resize(crop, image_size, interpolation=cv2.INTER_LINEAR)
    stretched = cv2.normalize(
        resized, None, 0.0, 255.0, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F
    )
    return stretched.astype(np.uint8)


def to_grayscale_bgr(image: np.ndarray) -> np.ndarray:
    """Convert uint8 BGR image to 3-channel grayscale."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.repeat(gray[:, :, None], 3, axis=2)


def hist8_single(image: np.ndarray) -> np.ndarray:
    """8-bin per-channel adaptive histogram over non-black pixels, L1-normalized per channel."""
    non_black = np.any(image != 0, axis=-1)
    if not np.any(non_black):
        return np.zeros(24, dtype=np.float32)
    out = np.zeros(24, dtype=np.float32)
    for ch in range(3):
        vals = image[:, :, ch][non_black]
        counts, _ = np.histogram(vals, bins=8)
        total = float(counts.sum())
        if total > 0.0:
            out[ch * 8 : (ch + 1) * 8] = counts.astype(np.float32) / total
    return out


def hist8_batch(images: np.ndarray) -> np.ndarray:
    """Compute 24-dim Koshkina 8-bin histograms for a batch of uint8 (N, H, W, 3) images."""
    if len(images) == 0:
        return np.zeros((0, 24), dtype=np.float32)
    out = np.empty((len(images), 24), dtype=np.float32)
    for i in range(len(images)):
        out[i] = hist8_single(images[i])
    return out


def soft_clustering_weights(
    features: np.ndarray, centers: np.ndarray, eps: float = SOFT_WEIGHT_EPS
) -> np.ndarray:
    """Fourth-power soft-clustering weights matching upstream dataloader.py (with eps guard)."""
    x = np.asarray(features, dtype=np.float64)
    c = np.asarray(centers, dtype=np.float64)
    d2 = np.sum((x[:, None, :] - c[None, :, :]) ** 2, axis=2) + eps
    d4 = d2**2
    inv = 1.0 / d4
    return inv / np.sum(inv, axis=1, keepdims=True)


def split_dev_clips(
    clip_games: dict[str, int], val_per_match: int = 4
) -> tuple[list[str], list[str]]:
    """Match-stratified deterministic split: last 4 clips per dev match -> val, rest -> train."""
    by_game: dict[int, list[str]] = {}
    for clip, game in sorted(clip_games.items()):
        by_game.setdefault(int(game), []).append(clip)
    train_clips, val_clips = [], []
    for game in sorted(by_game):
        ordered = sorted(by_game[game])
        if len(ordered) <= val_per_match:
            raise ValueError(
                f"game {game} has only {len(ordered)} clips (need > {val_per_match})"
            )
        train_clips.extend(ordered[:-val_per_match])
        val_clips.extend(ordered[-val_per_match:])
    return sorted(train_clips), sorted(val_clips)


def mine_clip_triplets(
    features: np.ndarray,
    gk_mask: np.ndarray,
    *,
    offset: int,
    seed: int,
    threshold: float = CONF_THRESHOLD,
) -> tuple[np.ndarray, dict[str, int]]:
    """Run 2-means on one clip and sample disjoint within-clip high-confidence triplets."""
    n = len(features)
    gk_total = int(np.asarray(gk_mask, dtype=bool).sum())
    if n < 4 or len(np.unique(features, axis=0)) < 2:
        return np.empty((0, 3), dtype=np.int32), {
            "total": n,
            "hc": 0,
            "gk_total": gk_total,
            "gk_hc": 0,
            "skipped": 1,
        }
    km = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(features)
    probs = soft_clustering_weights(features, km.cluster_centers_)
    i0 = np.flatnonzero(probs[:, 0] > threshold)
    i1 = np.flatnonzero(probs[:, 1] > threshold)
    gk_arr = np.asarray(gk_mask, dtype=bool)
    hc = len(i0) + len(i1)
    gk_hc = int(gk_arr[i0].sum() + gk_arr[i1].sum())
    if min(len(i0), len(i1)) < 2:
        return np.empty((0, 3), dtype=np.int32), {
            "total": n,
            "hc": hc,
            "gk_total": gk_total,
            "gk_hc": gk_hc,
            "skipped": 1,
        }
    rng = np.random.default_rng(seed)
    n0 = len(i0) // 2
    n1 = len(i1) // 2
    p0 = rng.choice(i0, size=(n0, 2), replace=False)
    neg0 = rng.choice(i1, size=(n0, 1), replace=True)
    p1 = rng.choice(i1, size=(n1, 2), replace=False)
    neg1 = rng.choice(i0, size=(n1, 1), replace=True)
    t0 = np.concatenate([p0, neg0], axis=1)
    t1 = np.concatenate([p1, neg1], axis=1)
    triplets = np.concatenate([t0, t1], axis=0).astype(np.int32) + int(offset)
    return triplets, {
        "total": n,
        "hc": hc,
        "gk_total": gk_total,
        "gk_hc": gk_hc,
        "skipped": 0,
    }


class TripletIndexDataset(Dataset):
    """Lazy uint8 triplet dataset (~3 GB RAM) with on-the-fly flip and triplet grayscale."""

    def __init__(
        self,
        images: np.ndarray,
        triplets: np.ndarray,
        *,
        augment: bool,
        grayscale_prob: float = 0.5,
        flip_prob: float = 0.5,
        seed: int = 0,
    ) -> None:
        self.images = images
        self.triplets = triplets
        self.augment = augment
        self.grayscale_prob = grayscale_prob
        self.flip_prob = flip_prob
        self.base_seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.triplets)

    def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
        chw = np.ascontiguousarray(img.transpose(2, 0, 1))
        return torch.from_numpy(chw).to(dtype=torch.float32).div_(255.0)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a_i, p_i, n_i = self.triplets[idx]
        imgs = [self.images[a_i], self.images[p_i], self.images[n_i]]
        if self.augment:
            rng = np.random.default_rng(self.base_seed + self.epoch * 10_000_003 + idx)
            if self.flip_prob > 0.0:
                imgs = [
                    im[:, ::-1] if rng.random() < self.flip_prob else im for im in imgs
                ]
            if self.grayscale_prob > 0.0 and rng.random() < self.grayscale_prob:
                imgs = [to_grayscale_bgr(im) for im in imgs]
        return (
            self._to_tensor(imgs[0]),
            self._to_tensor(imgs[1]),
            self._to_tensor(imgs[2]),
        )


@torch.no_grad()
def encode_images(
    model: ContrastNN,
    images: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """Encode uint8 (N, H, W, 3) images into float32 (N, 1024) embeddings."""
    model.eval()
    n = len(images)
    if n == 0:
        return np.zeros((0, 1024), dtype=np.float32)
    out = np.empty((n, 1024), dtype=np.float32)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        chunk = np.ascontiguousarray(images[start:stop].transpose(0, 3, 1, 2))
        tensor = (
            torch.from_numpy(chunk).to(device=device, dtype=torch.float32).div_(255.0)
        )
        emb = model.encode(tensor).detach().cpu().numpy()
        out[start:stop] = emb
    return out


# ---------------------------------------------------------------------------
# Scoring, n_burn, goalkeeper polarity, and paired statistics
# ---------------------------------------------------------------------------


def _ensure_local_imports() -> None:
    research_dir = resolve_tactifoot_research()
    for path in (str(research_dir), str(research_dir / "reporting")):
        if path not in sys.path:
            sys.path.insert(0, path)


def swap_accuracy(truth: np.ndarray, pred: np.ndarray) -> tuple[float, bool]:
    """Return optimal 2-way accuracy and whether labels should be flipped."""
    raw = float(np.mean(truth == pred))
    if raw < 0.5:
        return 1.0 - raw, True
    return raw, False


def gk_outfield_accuracy(
    truth: np.ndarray, pred: np.ndarray, gk_mask: np.ndarray
) -> tuple[float, float]:
    """GK and outfield crop accuracy inheriting the clip-level optimal 2-way swap."""
    _, flipped = swap_accuracy(truth, pred)
    aligned = 1 - pred if flipped else pred
    gk = np.asarray(gk_mask, dtype=bool)
    gk_acc = float(np.mean(aligned[gk] == truth[gk])) if np.any(gk) else float("nan")
    out_acc = (
        float(np.mean(aligned[~gk] == truth[~gk])) if np.any(~gk) else float("nan")
    )
    return gk_acc, out_acc


def score_clip_full(
    *,
    split: str,
    game: int,
    clip: str,
    config: str,
    train_seed: int,
    data: dict[str, np.ndarray],
    x: np.ndarray,
    gk_mask: np.ndarray,
    kmeans_seeds: tuple[int, ...] = KMEANS_SEEDS,
) -> list[dict[str, Any]]:
    """Score one clip across crop (all kmeans_seeds) and track_crop/vote/mean (seed 0)."""
    _ensure_local_imports()
    from analysis import kmeans, unit_scores

    rows: list[dict[str, Any]] = []
    for kseed in kmeans_seeds:
        pred = kmeans(x, seed=kseed)
        scores = unit_scores(data, pred, x if kseed == 0 else None)
        gk_acc, out_acc = gk_outfield_accuracy(data["y"], pred, gk_mask)
        allowed = None if kseed == 0 else ("crop",)
        for unit, info in scores.items():
            if allowed is not None and unit not in allowed:
                continue
            rows.append(
                {
                    "split": split,
                    "game": game,
                    "clip": clip,
                    "config": config,
                    "unit": unit,
                    "train_seed": train_seed,
                    "kmeans_seed": kseed,
                    "accuracy": float(info["accuracy"]),
                    "n": int(info["n"]),
                    "ties": int(info["ties"]) if "ties" in info else np.nan,
                    "gk_acc": gk_acc if unit == "crop" else float("nan"),
                    "outfield_acc": out_acc if unit == "crop" else float("nan"),
                }
            )
    return rows


def score_clip_nburn(
    *,
    split: str,
    game: int,
    clip: str,
    config: str,
    train_seed: int,
    data: dict[str, np.ndarray],
    x: np.ndarray,
    burn_grid: tuple[int, ...] = NBURN_GRID,
    tail_start_raw_frame: int = TAIL_START_RAW_FRAME,
) -> list[dict[str, Any]]:
    """Causal n_burn scoring on a fixed tail (raw frames >= 251), zero clip-level scaling."""
    frames = data["frame"]
    y = data["y"]
    tail_mask = frames >= tail_start_raw_frame
    n_eval = int(tail_mask.sum())
    rows: list[dict[str, Any]] = []
    for n_burn in burn_grid:
        eff = int(n_burn)
        burn_mask = frames <= (1 + 5 * (eff - 1))
        while int(burn_mask.sum()) < 2 and eff < 50:
            eff += 1
            burn_mask = frames <= (1 + 5 * (eff - 1))
        n_burn_crops = int(burn_mask.sum())
        single_team_gt = (
            bool(len(np.unique(y[burn_mask])) < 2) if n_burn_crops > 0 else True
        )
        feature_collapse = False
        if n_eval == 0 or n_burn_crops < 2:
            acc = float("nan")
        else:
            x_burn = x[burn_mask]
            if len(np.unique(x_burn, axis=0)) < 2:
                feature_collapse = True
                pred_tail = np.zeros(n_eval, dtype=int)
            else:
                km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(x_burn)
                pred_tail = km.predict(x[tail_mask])
            acc, _ = swap_accuracy(y[tail_mask], pred_tail)
        rows.append(
            {
                "split": split,
                "game": game,
                "clip": clip,
                "config": config,
                "train_seed": train_seed,
                "n_burn": int(n_burn),
                "accuracy": acc,
                "n_burn_crops": n_burn_crops,
                "n_eval_crops": n_eval,
                "effective_burn_frames": eff,
                "feature_collapse": feature_collapse,
                "single_team_burn_gt": single_team_gt,
            }
        )
    return rows


def score_common_sam2_pair(
    *,
    split: str,
    game: int,
    clip: str,
    base_data: dict[str, np.ndarray],
    sam2_data: dict[str, np.ndarray],
    sam2_x: np.ndarray,
    base_gk: np.ndarray,
    sam2_gk: np.ndarray,
    train_seed: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Refit k-means on common_crops() intersection for K6 and align n_burn tail for KD7/KD8."""
    _ensure_local_imports()
    from analysis import common_crops

    ia, ib = common_crops(base_data, sam2_data)
    base_sub = {k: v[ia] for k, v in base_data.items() if k != "x"}
    sam2_sub = {k: v[ib] for k, v in sam2_data.items() if k != "x"}
    base_x_sub = base_data["x"][ia]
    sam2_x_sub = sam2_x[ib]

    full_rows = []
    full_rows.extend(
        score_clip_full(
            split=split,
            game=game,
            clip=clip,
            config="common_sam2_baseline",
            train_seed=train_seed,
            data=base_sub,
            x=base_x_sub,
            gk_mask=base_gk[ia],
            kmeans_seeds=(0,),
        )
    )
    full_rows.extend(
        score_clip_full(
            split=split,
            game=game,
            clip=clip,
            config="common_sam2_koshkina_cnn",
            train_seed=train_seed,
            data=sam2_sub,
            x=sam2_x_sub,
            gk_mask=sam2_gk[ib],
            kmeans_seeds=(0,),
        )
    )
    nburn_rows = []
    nburn_rows.extend(
        score_clip_nburn(
            split=split,
            game=game,
            clip=clip,
            config="common_sam2_baseline",
            train_seed=train_seed,
            data=base_sub,
            x=base_x_sub,
        )
    )
    nburn_rows.extend(
        score_clip_nburn(
            split=split,
            game=game,
            clip=clip,
            config="common_sam2_koshkina_cnn",
            train_seed=train_seed,
            data=sam2_sub,
            x=sam2_x_sub,
        )
    )
    audit = {
        "split": split,
        "game": game,
        "clip": clip,
        "crops_r02": int(len(base_data["y"])),
        "crops_sam2": int(len(sam2_data["y"])),
        "crops_common": int(len(ia)),
        "dropped_r02": int(len(base_data["y"]) - len(ia)),
        "dropped_sam2": int(len(sam2_data["y"]) - len(ib)),
        "tracks_r02": int(len(np.unique(base_data["track"]))),
        "tracks_sam2": int(len(np.unique(sam2_data["track"]))),
        "tracks_common": int(len(np.unique(base_sub["track"]))),
    }
    return full_rows, nburn_rows, audit


def _paired_summary(
    left: pd.Series, right: pd.Series, *, include_p: bool
) -> dict[str, Any]:
    _ensure_local_imports()
    from electronics_revision_analyses import interval

    common = left.index.intersection(right.index)
    a = left.loc[common].sort_index()
    b = right.loc[common].sort_index()
    if len(a) == 0:
        raise ValueError("no overlapping clips for paired comparison")
    d = (a - b).round(12)
    low, high = interval(d)
    row: dict[str, Any] = {
        "clips": int(len(d)),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff": float(d.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "wins": int((d > 0).sum()),
        "ties": int((d == 0).sum()),
        "losses": int((d < 0).sum()),
        "p": (
            (float(stats.wilcoxon(d.to_numpy()).pvalue) if (d != 0).any() else 1.0)
            if include_p
            else float("nan")
        ),
    }
    for game, value in d.groupby(level="game").mean().items():
        row[f"diff_match_{int(game)}"] = float(value)
    return row


def compute_paired_statistics(
    per_clip: pd.DataFrame,
    nburn: pd.DataFrame,
    frozen_cfg: dict[str, Any],
    *,
    split: str = "test",
) -> pd.DataFrame:
    """Compute pre-frozen post-review family K1..K6 (Holm-adjusted) and descriptive KD1..KD9."""
    _ensure_local_imports()
    from electronics_revision_analyses import holm

    def get_full(config: str, unit: str, seed_mean: bool = False) -> pd.Series:
        mask = (
            per_clip["split"].eq(split)
            & per_clip["config"].eq(config)
            & per_clip["unit"].eq(unit)
            & per_clip["kmeans_seed"].eq(0)
        )
        part = per_clip[mask]
        if seed_mean:
            return part.groupby(["game", "clip"])["accuracy"].mean().sort_index()
        return (
            part[part["train_seed"].eq(0)]
            .set_index(["game", "clip"])["accuracy"]
            .sort_index()
        )

    def get_nburn(config: str, n_burn: int, *, nominal_only: bool) -> pd.Series:
        mask = (
            nburn["split"].eq(split)
            & nburn["config"].eq(config)
            & nburn["train_seed"].eq(0)
            & nburn["n_burn"].eq(n_burn)
            & nburn["accuracy"].notna()
        )
        if nominal_only:
            mask = mask & nburn["effective_burn_frames"].eq(n_burn)
        return nburn[mask].set_index(["game", "clip"])["accuracy"].sort_index()

    def eval_spec(spec: dict[str, Any], *, include_p: bool) -> dict[str, Any]:
        kind = spec["kind"]
        if kind == "full_clip":
            left = get_full(spec["a"], spec["a_unit"])
            right = get_full(spec["b"], spec["b_unit"])
        elif kind == "full_clip_seed_mean":
            left = get_full(spec["a"], spec["a_unit"], seed_mean=False)
            right = get_full(spec["b"], spec["b_unit"], seed_mean=True)
        elif kind in ("nburn_nominal", "nburn_common_sam2"):
            n_b = int(spec["n_burn"])
            left = get_nburn(spec["a"], n_b, nominal_only=True)
            right = get_nburn(spec["b"], n_b, nominal_only=True)
        else:
            raise ValueError(f"unknown comparison kind: {kind}")
        res = _paired_summary(left, right, include_p=include_p)
        return {
            "id": spec["id"],
            "family": "confirmatory" if include_p else "descriptive",
            "split": split,
            "kind": kind,
            "a": spec["a"],
            "a_unit": spec.get("a_unit", f"nburn_{spec.get('n_burn')}"),
            "b": spec["b"],
            "b_unit": spec.get("b_unit", f"nburn_{spec.get('n_burn')}"),
            **res,
        }

    conf_rows = [eval_spec(item, include_p=True) for item in frozen_cfg["comparisons"]]
    conf_df = pd.DataFrame(conf_rows)
    conf_df["p_holm"] = holm(conf_df["p"].to_numpy())

    desc_rows = [
        eval_spec(item, include_p=False)
        for item in frozen_cfg.get("descriptive_comparisons", [])
    ]
    desc_df = pd.DataFrame(desc_rows)
    if not desc_df.empty:
        desc_df["p_holm"] = float("nan")
    return pd.concat([conf_df, desc_df], ignore_index=True)


# ---------------------------------------------------------------------------
# Freeze gate, provenance hashing, crop export, and training orchestration
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head_sha() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
    ).strip()


def verify_frozen_gate(
    frozen_path: Path,
    script_path: Path,
    *,
    dev_manifest_path: Path | None = None,
    allow_dirty_dry_run: bool = False,
) -> dict[str, Any]:
    """Verify frozen config and script are clean/committed before touching held-out data."""
    if not frozen_path.is_file():
        raise RuntimeError(f"frozen config missing: {frozen_path}")
    if not allow_dirty_dry_run:
        repo_root = Path(
            subprocess.check_output(
                ["git", "rev-parse", "--show-toplevel"], cwd=HERE, text=True
            ).strip()
        )
        rel_paths = [
            str(frozen_path.resolve().relative_to(repo_root)),
            str(script_path.resolve().relative_to(repo_root)),
        ]
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--", *rel_paths], cwd=repo_root, text=True
        ).strip()
        if dirty:
            raise RuntimeError(
                f"held-out gate blocked: uncommitted changes in frozen files:\n{dirty}"
            )
    manifest_info: dict[str, Any] = {}
    if dev_manifest_path is not None:
        manifest = json.loads(dev_manifest_path.read_text())
        if manifest.get("koshkina_py_sha256") != sha256_file(script_path):
            raise RuntimeError(
                "held-out gate blocked: koshkina.py SHA-256 differs from dev manifest"
            )
        for key, rec in manifest.get("checkpoints", {}).items():
            ckpt = Path(rec["path"])
            if not ckpt.is_file() or sha256_file(ckpt) != rec["sha256"]:
                raise RuntimeError(
                    f"held-out gate blocked: checkpoint mismatch for {key} ({ckpt})"
                )
        manifest_info = manifest
    return {
        "git_head": git_head_sha(),
        "frozen_config_sha256": sha256_file(frozen_path),
        "koshkina_py_sha256": sha256_file(script_path),
        "dev_manifest": manifest_info,
    }


def _clip_list(split: str, limit: int | None) -> list[Path]:
    _ensure_local_imports()
    from january import SPLITS

    return sorted(
        p for p in (SPLITS / split).iterdir() if (p / "seqinfo.ini").is_file()
    )[:limit]


def export_regime_crops(
    exp: Any,
    regime: str,
    split: str,
    cache_root: Path,
    features_job: Path,
    *,
    limit: int | None = None,
    sam2_cropper: Any = None,
) -> dict[str, Path]:
    """Extract and preprocess crops for one regime/split, verifying index parity vs reference job."""
    _ensure_local_imports()
    from extract import game_id, track_roles
    from january import Clip, experiment_args, usable

    out_dir = cache_root / regime / split
    out_dir.mkdir(parents=True, exist_ok=True)
    args = experiment_args(exp, cache_root / "_unused", "clip")
    ref_sub = "crop_0.2" if regime == "r02" else "sam2_mask"
    clip_paths: dict[str, Path] = {}
    for seq_dir in _clip_list(split, limit):
        clip_name = seq_dir.name
        target = out_dir / f"{clip_name}.npz"
        if target.is_file():
            clip_paths[clip_name] = target
            continue
        t0 = time.perf_counter()
        clip = Clip(exp, seq_dir, args)
        if regime == "r02":
            raw_crops, raw_labels, raw_infos = clip.center([0.2])[0.2]
        elif regime == "sam2":
            raw_crops, raw_labels, raw_infos = clip.masked("sam2_mask", sam2_cropper)
        else:
            raise ValueError(f"unknown regime: {regime}")
        roles = track_roles(seq_dir)
        images, labels, frames, tracks, gk = [], [], [], [], []
        for crop, label, info in zip(raw_crops, raw_labels, raw_infos, strict=True):
            if not usable(crop):
                continue
            images.append(preprocess_crop(crop))
            labels.append(int(label))
            frames.append(int(info.frame_index))
            tid = int(info.player_id)
            tracks.append(tid)
            gk.append(roles.get(tid) == "goalkeeper")
        img_arr = (
            np.stack(images, axis=0).astype(np.uint8)
            if images
            else np.zeros((0, IMAGE_SIZE[1], IMAGE_SIZE[0], 3), dtype=np.uint8)
        )
        lab_arr = np.asarray(labels, dtype=np.int32)
        fr_arr = np.asarray(frames, dtype=np.int32)
        tr_arr = np.asarray(tracks, dtype=np.int32)
        gk_arr = np.asarray(gk, dtype=bool)

        ref_path = (
            features_job / split / "rgb" / ref_sub / "clip" / f"{clip_name.lower()}.npz"
        )
        if not ref_path.is_file():
            raise FileNotFoundError(f"reference feature file missing: {ref_path}")
        with np.load(ref_path) as ref:
            if not (
                np.array_equal(fr_arr, ref["frame_index"].astype(np.int32))
                and np.array_equal(tr_arr, ref["player_id"].astype(np.int32))
                and np.array_equal(lab_arr, ref["labels"].astype(np.int32))
            ):
                raise RuntimeError(
                    f"crop index mismatch vs {ref_path} for {regime}/{split}/{clip_name}"
                )

        np.savez(
            target,
            images=img_arr,
            labels=lab_arr,
            frame_index=fr_arr,
            player_id=tr_arr,
            is_goalkeeper=gk_arr,
            game=np.int32(game_id(seq_dir)),
        )
        clip_paths[clip_name] = target
        print(
            f"exported {regime}/{split}/{clip_name}: n={len(lab_arr)} in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    return clip_paths


def load_cached_clip(path: Path) -> dict[str, Any]:
    with np.load(path) as data:
        return {
            "images": data["images"],
            "y": data["labels"].astype(int),
            "frame": data["frame_index"].astype(int),
            "track": data["player_id"].astype(int),
            "gk": data["is_goalkeeper"].astype(bool),
            "game": int(data["game"]),
        }


def _hist8_worker(path_str: str) -> tuple[str, np.ndarray]:
    with np.load(path_str) as data:
        return Path(path_str).stem, hist8_batch(data["images"])


def compute_hist8_for_clips(
    clip_paths: dict[str, Path], workers: int
) -> dict[str, np.ndarray]:
    if workers <= 1 or len(clip_paths) <= 1:
        return {
            name: hist8_batch(load_cached_clip(p)["images"])
            for name, p in clip_paths.items()
        }
    out: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for name, feats in pool.map(
            _hist8_worker, [str(p) for p in clip_paths.values()]
        ):
            out[name] = feats
    return out


def _mine_subset(
    clip_names: list[str],
    offsets: dict[str, int],
    clip_feats: dict[str, np.ndarray],
    clip_gks: dict[str, np.ndarray],
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    chunks = []
    agg = {"total": 0, "hc": 0, "gk_total": 0, "gk_hc": 0, "skipped": 0}
    for idx, name in enumerate(clip_names):
        trip, st = mine_clip_triplets(
            clip_feats[name], clip_gks[name], offset=offsets[name], seed=seed + idx
        )
        if len(trip) > 0:
            chunks.append(trip)
        for k in agg:
            agg[k] += st[k]
    triplets = (
        np.concatenate(chunks, axis=0) if chunks else np.empty((0, 3), dtype=np.int32)
    )
    return triplets, {
        "n_clips": len(clip_names),
        "skipped_clips": agg["skipped"],
        "n_triplets": int(len(triplets)),
        "hc_fraction": agg["hc"] / max(agg["total"], 1),
        "gk_hc_fraction": agg["gk_hc"] / max(agg["gk_total"], 1),
    }


def _run_stage_epochs(
    model: ContrastNN,
    train_ds: TripletIndexDataset,
    val_ds: TripletIndexDataset,
    *,
    stage: int,
    n_epochs: int,
    stage_lr: float,
    batch_size: int,
    patience: int,
    device: torch.device,
    regime: str,
    train_seed: int,
    stage_stats: dict[str, Any],
    seed_gen: torch.Generator,
    max_epochs_override: int | None = None,
) -> tuple[ContrastNN, bool, list[dict[str, Any]]]:
    criterion = nn.TripletMarginLoss(margin=1.0, p=2.0, eps=1e-6)
    optimizer = torch.optim.Adam(model.parameters(), lr=stage_lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        generator=seed_gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    early_stopped = False
    logs: list[dict[str, Any]] = []
    limit_ep = (
        min(n_epochs, max_epochs_override)
        if max_epochs_override is not None
        else n_epochs
    )

    for ep in range(limit_ep):
        t0 = time.perf_counter()
        train_ds.set_epoch(stage * 1000 + ep)
        model.train()
        tr_sum, tr_n = 0.0, 0
        for a, p, n in train_loader:
            a = a.to(device, non_blocking=True)
            p = p.to(device, non_blocking=True)
            n = n.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model.encode(a), model.encode(p), model.encode(n))
            loss.backward()
            optimizer.step()
            bs = a.size(0)
            tr_sum += float(loss.item()) * bs
            tr_n += bs
        train_loss = tr_sum / max(tr_n, 1)

        model.eval()
        val_sum, val_n = 0.0, 0
        with torch.no_grad():
            for a, p, n in val_loader:
                a = a.to(device, non_blocking=True)
                p = p.to(device, non_blocking=True)
                n = n.to(device, non_blocking=True)
                loss = criterion(model.encode(a), model.encode(p), model.encode(n))
                bs = a.size(0)
                val_sum += float(loss.item()) * bs
                val_n += bs
        val_loss = val_sum / max(val_n, 1)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        wall_s = time.perf_counter() - t0
        logs.append(
            {
                "regime": regime,
                "train_seed": train_seed,
                "stage": stage,
                "epoch": ep,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": cur_lr,
                "hc_fraction": stage_stats["hc_fraction"],
                "gk_hc_fraction": stage_stats["gk_hc_fraction"],
                "skipped_clips": stage_stats["skipped_clips"],
                "n_train_triplets": stage_stats["n_triplets"],
                "wall_s": wall_s,
            }
        )
        print(
            f"[{regime} s={train_seed}] stage={stage} ep={ep} lr={cur_lr:.2e} "
            f"tr={train_loss:.5f} val={val_loss:.5f} hc={stage_stats['hc_fraction']:.3f} "
            f"({wall_s:.1f}s)",
            flush=True,
        )
        if no_improve >= patience or train_loss == 0.0:
            early_stopped = True
            break

    model.load_state_dict(best_state)
    return model, early_stopped, logs


def train_contrastnn(
    *,
    regime: str,
    train_seed: int,
    dev_clips: dict[str, dict[str, Any]],
    hist8_feats: dict[str, np.ndarray],
    device: torch.device,
    microbench: bool = False,
) -> tuple[ContrastNN, list[dict[str, Any]], dict[str, Any]]:
    """Train ContrastNN unsupervised on 45 train + 12 deterministic val dev clips."""
    seed_everything(train_seed)
    clip_games = {name: d["game"] for name, d in dev_clips.items()}
    val_per_match = (
        4 if min(pd.Series(list(clip_games.values())).value_counts()) > 4 else 1
    )
    train_names, val_names = split_dev_clips(clip_games, val_per_match=val_per_match)

    ordered_names = sorted(dev_clips)
    offsets: dict[str, int] = {}
    cursor = 0
    for name in ordered_names:
        offsets[name] = cursor
        cursor += len(dev_clips[name]["images"])
    all_images = np.concatenate([dev_clips[n]["images"] for n in ordered_names], axis=0)
    clip_gks = {n: dev_clips[n]["gk"] for n in ordered_names}

    model = ContrastNN().to(device)
    gen = torch.Generator()
    gen.manual_seed(train_seed)
    all_logs: list[dict[str, Any]] = []
    meta: dict[str, Any] = {
        "train_clips": len(train_names),
        "val_clips": len(val_names),
        "aborted_collapse": False,
    }

    # Stage 1: histogram-seeded
    t_mine1 = time.perf_counter()
    tr_trip, tr_stats = _mine_subset(
        train_names, offsets, hist8_feats, clip_gks, seed=train_seed * 10_000 + 100
    )
    va_trip, va_stats = _mine_subset(
        val_names, offsets, hist8_feats, clip_gks, seed=train_seed * 10_000 + 500
    )
    mine1_s = time.perf_counter() - t_mine1
    if len(tr_trip) == 0 or len(va_trip) == 0:
        raise RuntimeError(
            f"Stage 1 empty triplets ({regime}, seed={train_seed}): tr={len(tr_trip)}, va={len(va_trip)}"
        )
    tr_ds = TripletIndexDataset(
        all_images,
        tr_trip,
        augment=True,
        grayscale_prob=0.5,
        flip_prob=0.5,
        seed=train_seed * 100_000 + 1,
    )
    va_ds = TripletIndexDataset(all_images, va_trip, augment=False)
    model, _, logs1 = _run_stage_epochs(
        model,
        tr_ds,
        va_ds,
        stage=1,
        n_epochs=30,
        stage_lr=1e-4,
        batch_size=100,
        patience=3,
        device=device,
        regime=regime,
        train_seed=train_seed,
        stage_stats=tr_stats,
        seed_gen=gen,
        max_epochs_override=1 if microbench else None,
    )
    all_logs.extend(logs1)

    if microbench:
        t_ref = time.perf_counter()
        emb_feats = {
            n: encode_images(model, dev_clips[n]["images"], device)
            for n in ordered_names
        }
        tr2, tr2_st = _mine_subset(
            train_names, offsets, emb_feats, clip_gks, seed=train_seed * 10_000 + 200
        )
        ref_s = time.perf_counter() - t_ref
        meta.update(
            {
                "stage1_mine_s": mine1_s,
                "stage1_epoch_s": logs1[0]["wall_s"],
                "stage2_refresh_s": ref_s,
                "stage2_triplets": len(tr2),
                "stage2_hc_fraction": tr2_st["hc_fraction"],
                "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / 1024.0,
                "peak_vram_mb": (
                    torch.cuda.max_memory_allocated(device) / (1024.0**2)
                    if device.type == "cuda"
                    else 0.0
                ),
            }
        )
        return model, all_logs, meta

    # Stages 2+: embedding-refreshed (Stage 2 starts at 1e-4, decay *= 0.5 AFTER each stage)
    stage_lr = 1e-4
    stage = 2
    epoch_counter = 10  # matches upstream embedding_network.py:124
    done = False
    while not done and epoch_counter <= 500:
        prev_state = copy.deepcopy(model.state_dict())
        emb_feats = {
            n: encode_images(model, dev_clips[n]["images"], device)
            for n in ordered_names
        }
        tr_trip, tr_stats = _mine_subset(
            train_names,
            offsets,
            emb_feats,
            clip_gks,
            seed=train_seed * 10_000 + stage * 100,
        )
        va_trip, va_stats = _mine_subset(
            val_names,
            offsets,
            emb_feats,
            clip_gks,
            seed=train_seed * 10_000 + stage * 100 + 50,
        )
        if (
            tr_stats["skipped_clips"] > 0.5 * len(train_names)
            or len(tr_trip) == 0
            or len(va_trip) == 0
        ):
            print(
                f"[{regime} s={train_seed}] stage={stage} collapse/empty val "
                f"(skipped={tr_stats['skipped_clips']}/{len(train_names)}, va={len(va_trip)}); retaining stage {stage - 1}",
                flush=True,
            )
            model.load_state_dict(prev_state)
            meta["aborted_collapse"] = True
            break
        tr_ds = TripletIndexDataset(
            all_images,
            tr_trip,
            augment=True,
            grayscale_prob=0.5,
            flip_prob=0.5,
            seed=train_seed * 100_000 + stage,
        )
        va_ds = TripletIndexDataset(all_images, va_trip, augment=False)
        model, done, logs_s = _run_stage_epochs(
            model,
            tr_ds,
            va_ds,
            stage=stage,
            n_epochs=10,
            stage_lr=stage_lr,
            batch_size=100,
            patience=3,
            device=device,
            regime=regime,
            train_seed=train_seed,
            stage_stats=tr_stats,
            seed_gen=gen,
        )
        all_logs.extend(logs_s)
        epoch_counter += 10
        stage_lr *= 0.5
        stage += 1

    meta["total_stages"] = stage - 1
    meta["total_epochs_run"] = len(all_logs)
    return model, all_logs, meta


def _load_reference_npz(path: Path) -> dict[str, np.ndarray]:
    _ensure_local_imports()
    from analysis import load

    return load(path)


def _score_embedding_split(
    *,
    split: str,
    regime: str,
    config_cnn: str,
    config_hist: str,
    train_seed: int,
    clip_paths: dict[str, Path],
    model: ContrastNN,
    hist8_feats: dict[str, np.ndarray] | None,
    device: torch.device,
    emb_out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    """Extract embeddings, save .npz on omarchy, and score full-clip + n_burn."""
    emb_out_dir.mkdir(parents=True, exist_ok=True)
    full_rows: list[dict[str, Any]] = []
    nburn_rows: list[dict[str, Any]] = []
    embeddings_by_clip: dict[str, np.ndarray] = {}
    for clip_name, path in sorted(clip_paths.items()):
        c = load_cached_clip(path)
        emb = encode_images(model, c["images"], device)
        embeddings_by_clip[clip_name] = emb
        np.savez(
            emb_out_dir / f"{clip_name.lower()}.npz",
            features=emb.astype(np.float32),
            labels=c["y"].astype(np.int32),
            frame_index=c["frame"].astype(np.int32),
            player_id=c["track"].astype(np.int32),
        )
        data = {"y": c["y"], "frame": c["frame"], "track": c["track"]}
        full_rows.extend(
            score_clip_full(
                split=split,
                game=c["game"],
                clip=clip_name,
                config=config_cnn,
                train_seed=train_seed,
                data=data,
                x=emb,
                gk_mask=c["gk"],
                kmeans_seeds=KMEANS_SEEDS if train_seed == 0 else (0,),
            )
        )
        if train_seed == 0:
            nburn_rows.extend(
                score_clip_nburn(
                    split=split,
                    game=c["game"],
                    clip=clip_name,
                    config=config_cnn,
                    train_seed=0,
                    data=data,
                    x=emb,
                )
            )
            if hist8_feats is not None:
                h = hist8_feats[clip_name]
                full_rows.extend(
                    score_clip_full(
                        split=split,
                        game=c["game"],
                        clip=clip_name,
                        config=config_hist,
                        train_seed=0,
                        data=data,
                        x=h,
                        gk_mask=c["gk"],
                        kmeans_seeds=KMEANS_SEEDS,
                    )
                )
                nburn_rows.extend(
                    score_clip_nburn(
                        split=split,
                        game=c["game"],
                        clip=clip_name,
                        config=config_hist,
                        train_seed=0,
                        data=data,
                        x=h,
                    )
                )
    return full_rows, nburn_rows, embeddings_by_clip


def _score_reference_baselines(
    *,
    split: str,
    r02_paths: dict[str, Path],
    sam2_paths: dict[str, Path],
    sam2_embs: dict[str, np.ndarray],
    features_job: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Score reference CLIP+RGB, SigLIP+RGB, SAM2 CLIP+RGB, and common_crops K6/KD7/KD8."""
    full_rows: list[dict[str, Any]] = []
    nburn_rows: list[dict[str, Any]] = []
    common_audits: list[dict[str, Any]] = []

    _ensure_local_imports()
    from january import CACHE

    base_root = CACHE if split == "train" else (features_job / split)
    fresh_root = features_job / split

    for clip_name in sorted(r02_paths):
        c_r02 = load_cached_clip(r02_paths[clip_name])
        game = c_r02["game"]
        base_ref = _load_reference_npz(
            base_root / "rgb" / "crop_0.2" / "clip" / f"{clip_name.lower()}.npz"
        )
        sig_ref = _load_reference_npz(
            base_root / "rgb" / "crop_0.2" / "siglip" / f"{clip_name.lower()}.npz"
        )
        sam2_ref = _load_reference_npz(
            fresh_root / "rgb" / "sam2_mask" / "clip" / f"{clip_name.lower()}.npz"
        )
        # Verify crop parity and score full-clip + n_burn (zero StandardScaler!)
        for cfg_name, ref_d, gk_m, do_nburn in (
            ("baseline", base_ref, c_r02["gk"], True),
            ("siglip_rgb", sig_ref, c_r02["gk"], True),
        ):
            full_rows.extend(
                score_clip_full(
                    split=split,
                    game=game,
                    clip=clip_name,
                    config=cfg_name,
                    train_seed=0,
                    data=ref_d,
                    x=ref_d["x"],
                    gk_mask=gk_m,
                    kmeans_seeds=(0,),
                )
            )
            if do_nburn:
                nburn_rows.extend(
                    score_clip_nburn(
                        split=split,
                        game=game,
                        clip=clip_name,
                        config=cfg_name,
                        train_seed=0,
                        data=ref_d,
                        x=ref_d["x"],
                    )
                )
        if clip_name in sam2_paths:
            c_sam2 = load_cached_clip(sam2_paths[clip_name])
            full_rows.extend(
                score_clip_full(
                    split=split,
                    game=game,
                    clip=clip_name,
                    config="sam2",
                    train_seed=0,
                    data=sam2_ref,
                    x=sam2_ref["x"],
                    gk_mask=c_sam2["gk"],
                    kmeans_seeds=(0,),
                )
            )
            cf_rows, cn_rows, audit = score_common_sam2_pair(
                split=split,
                game=game,
                clip=clip_name,
                base_data=base_ref,
                sam2_data={
                    "y": c_sam2["y"],
                    "frame": c_sam2["frame"],
                    "track": c_sam2["track"],
                },
                sam2_x=sam2_embs[clip_name],
                base_gk=c_r02["gk"],
                sam2_gk=c_sam2["gk"],
                train_seed=0,
            )
            full_rows.extend(cf_rows)
            nburn_rows.extend(cn_rows)
            common_audits.append(audit)
    return full_rows, nburn_rows, common_audits


def _run_hockey_dev_sanity(
    *,
    weights_path: Path,
    r02_dev_paths: dict[str, Path],
    sam2_dev_paths: dict[str, Path],
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Dev-only tensor-parity and zero-shot cross-sport check using upstream hockey weights."""
    if not weights_path.is_file():
        return [], {"ran": False, "reason": f"weights not found at {weights_path}"}
    model = ContrastNN().to(device)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    rows: list[dict[str, Any]] = []
    for cfg, paths in (
        ("koshkina_hockey_r02", r02_dev_paths),
        ("koshkina_hockey_sam2", sam2_dev_paths),
    ):
        for clip_name, p in sorted(paths.items()):
            c = load_cached_clip(p)
            emb = encode_images(model, c["images"], device)
            rows.extend(
                score_clip_full(
                    split="train",
                    game=c["game"],
                    clip=clip_name,
                    config=cfg,
                    train_seed=0,
                    data={"y": c["y"], "frame": c["frame"], "track": c["track"]},
                    x=emb,
                    gk_mask=c["gk"],
                    kmeans_seeds=(0,),
                )
            )
    summary: dict[str, Any] = {
        "ran": True,
        "weights_path": str(weights_path),
        "weights_sha256": sha256_file(weights_path),
        "strict_state_dict_parity": True,
    }
    if rows:
        df = pd.DataFrame(rows)
        for cfg in ("koshkina_hockey_r02", "koshkina_hockey_sam2"):
            sub = df[df["config"].eq(cfg) & df["unit"].eq("crop")]
            if not sub.empty:
                summary[f"{cfg}_dev_crop_acc"] = float(sub["accuracy"].mean())
    return rows, summary


def _env_metadata(device: torch.device) -> dict[str, Any]:
    pkgs = (
        "numpy scipy scikit-learn pandas torch torchvision opencv-python pillow".split()
    )
    return {
        "python": platform.python_version(),
        "packages": {name: metadata.version(name) for name in pkgs},
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }


def _verify_baseline_parity(per_clip: pd.DataFrame, split: str) -> dict[str, float]:
    """Assert our re-scored baseline/siglip_rgb/sam2 match reporting/cache/per_clip.csv."""
    pub_path = (
        resolve_tactifoot_research()
        / "reporting"
        / "cache"
        / "electronics_revision"
        / "per_clip.csv"
    )
    if not pub_path.is_file():
        return {}
    pub = pd.read_csv(pub_path)
    gaps: dict[str, float] = {}
    for cfg in ("baseline", "siglip_rgb", "sam2"):
        for unit in ("crop", "mean"):
            new_s = per_clip[
                per_clip["split"].eq(split)
                & per_clip["config"].eq(cfg)
                & per_clip["unit"].eq(unit)
                & per_clip["train_seed"].eq(0)
                & per_clip["kmeans_seed"].eq(0)
            ].set_index("clip")["accuracy"]
            old_s = pub[
                pub["split"].eq(split)
                & pub["config"].eq(cfg)
                & pub["unit"].eq(unit)
                & pub["seed"].eq(0)
            ].set_index("clip")["accuracy"]
            common = new_s.index.intersection(old_s.index)
            if len(common) == 0:
                continue
            gap = float((new_s.loc[common] - old_s.loc[common]).abs().max())
            gaps[f"{split}_{cfg}_{unit}_max_abs_gap"] = gap
            if gap > 1e-6:
                raise RuntimeError(
                    f"parity mismatch vs per_clip.csv for {split}/{cfg}/{unit}: {gap}"
                )
    return gaps


def main() -> None:
    cv2.setNumThreads(0)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("microbench", "dev", "heldout", "all"),
        required=True,
    )
    parser.add_argument("--frozen-config", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--tactifoot-research", type=Path, default=None)
    parser.add_argument("--dev-job-dir", type=Path, default=None)
    parser.add_argument("--crop-cache", type=Path, default=None)
    parser.add_argument("--features-job", type=Path, default=DEFAULT_FEATURES_JOB)
    parser.add_argument("--hockey-weights", type=Path, default=DEFAULT_HOCKEY_WEIGHTS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--allow-dirty-dry-run", action="store_true")
    args = parser.parse_args()

    resolve_tactifoot_research(args.tactifoot_research)

    if args.allow_dirty_dry_run and args.limit is None:
        raise RuntimeError("--allow-dirty-dry-run is permitted only with --limit")

    out = Path(os.environ.get("TF_OUT", "."))
    out.mkdir(parents=True, exist_ok=True)
    crop_cache = args.crop_cache or (out / "crops")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frozen_cfg = json.loads(args.frozen_config.read_text())
    script_path = Path(__file__).resolve()

    gate_info: dict[str, Any] = {}
    if args.stage in ("heldout", "all"):
        manifest_path = (
            args.dev_job_dir / "checkpoint_manifest.json"
            if args.stage == "heldout" and args.dev_job_dir is not None
            else None
        )
        if args.stage == "heldout" and manifest_path is None:
            raise RuntimeError("--stage heldout requires --dev-job-dir")
        gate_info = verify_frozen_gate(
            args.frozen_config,
            script_path,
            dev_manifest_path=manifest_path,
            allow_dirty_dry_run=args.allow_dirty_dry_run,
        )

    _ensure_local_imports()
    from january import load_experiment, make_sam2

    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    exp = load_experiment()
    exp.configure_logging("WARNING")

    # ------------------------------------------------------------------
    # MICROBENCH: 1 epoch + 1 pseudo-label refresh on dev r=0.2
    # ------------------------------------------------------------------
    if args.stage == "microbench":
        t0 = time.perf_counter()
        r02_dev = export_regime_crops(
            exp, "r02", "train", crop_cache, args.features_job, limit=args.limit
        )
        timings["export_r02_train_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        hist8_dev = compute_hist8_for_clips(r02_dev, args.workers)
        timings["hist8_r02_train_s"] = time.perf_counter() - t0
        dev_clips = {n: load_cached_clip(p) for n, p in r02_dev.items()}
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        _, logs, meta = train_contrastnn(
            regime="r02",
            train_seed=0,
            dev_clips=dev_clips,
            hist8_feats=hist8_dev,
            device=device,
            microbench=True,
        )
        report = {
            "stage": "microbench",
            "env": _env_metadata(device),
            "timings": timings,
            "microbench": meta,
            "log": logs,
        }
        (out / "koshkina_microbench.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(json.dumps(report, indent=2), flush=True)
        return

    all_full_rows: list[dict[str, Any]] = []
    all_nburn_rows: list[dict[str, Any]] = []
    all_train_logs: list[dict[str, Any]] = []
    all_common_audits: list[dict[str, Any]] = []
    train_meta: dict[str, Any] = {}
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checkpoints: dict[str, Path] = {}
    hockey_summary: dict[str, Any] = {}
    parity_gaps: dict[str, float] = {}

    r02_seeds = tuple(
        int(s) for s in frozen_cfg["approved_scope"]["regimes"]["r02"]["train_seeds"]
    )
    sam2_seeds = tuple(
        int(s) for s in frozen_cfg["approved_scope"]["regimes"]["sam2"]["train_seeds"]
    )

    # ------------------------------------------------------------------
    # DEV STAGE (or first half of ALL)
    # ------------------------------------------------------------------
    if args.stage in ("dev", "all"):
        t0 = time.perf_counter()
        r02_dev = export_regime_crops(
            exp, "r02", "train", crop_cache, args.features_job, limit=args.limit
        )
        timings["export_r02_train_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        sam2_cropper = make_sam2(exp, audit=False)
        sam2_dev = export_regime_crops(
            exp,
            "sam2",
            "train",
            crop_cache,
            args.features_job,
            limit=args.limit,
            sam2_cropper=sam2_cropper,
        )
        timings["export_sam2_train_s"] = time.perf_counter() - t0
        del sam2_cropper
        if device.type == "cuda":
            torch.cuda.empty_cache()

        t0 = time.perf_counter()
        hist8_r02_dev = compute_hist8_for_clips(r02_dev, args.workers)
        hist8_sam2_dev = compute_hist8_for_clips(sam2_dev, args.workers)
        timings["hist8_train_s"] = time.perf_counter() - t0

        # Train & score r=0.2 (3 seeds)
        dev_r02_loaded = {n: load_cached_clip(p) for n, p in r02_dev.items()}
        for s in r02_seeds:
            t0 = time.perf_counter()
            model, logs, meta = train_contrastnn(
                regime="r02",
                train_seed=s,
                dev_clips=dev_r02_loaded,
                hist8_feats=hist8_r02_dev,
                device=device,
            )
            timings[f"train_r02_seed{s}_s"] = time.perf_counter() - t0
            all_train_logs.extend(logs)
            train_meta[f"r02_seed{s}"] = meta
            ckpt = ckpt_dir / f"contrastnn_r02_seed{s}.pt"
            torch.save(model.state_dict(), ckpt)
            checkpoints[f"r02_seed{s}"] = ckpt
            f_rows, n_rows, _ = _score_embedding_split(
                split="train",
                regime="r02",
                config_cnn="koshkina_cnn_r02",
                config_hist="koshkina_hist8_r02",
                train_seed=s,
                clip_paths=r02_dev,
                model=model,
                hist8_feats=hist8_r02_dev if s == 0 else None,
                device=device,
                emb_out_dir=out / "embeddings" / "train" / f"r02_seed{s}",
            )
            all_full_rows.extend(f_rows)
            all_nburn_rows.extend(n_rows)
        del dev_r02_loaded

        # Train & score SAM2 (seed 0)
        dev_sam2_loaded = {n: load_cached_clip(p) for n, p in sam2_dev.items()}
        sam2_dev_embs: dict[str, np.ndarray] = {}
        for s in sam2_seeds:
            t0 = time.perf_counter()
            model, logs, meta = train_contrastnn(
                regime="sam2",
                train_seed=s,
                dev_clips=dev_sam2_loaded,
                hist8_feats=hist8_sam2_dev,
                device=device,
            )
            timings[f"train_sam2_seed{s}_s"] = time.perf_counter() - t0
            all_train_logs.extend(logs)
            train_meta[f"sam2_seed{s}"] = meta
            ckpt = ckpt_dir / f"contrastnn_sam2_seed{s}.pt"
            torch.save(model.state_dict(), ckpt)
            checkpoints[f"sam2_seed{s}"] = ckpt
            f_rows, n_rows, embs = _score_embedding_split(
                split="train",
                regime="sam2",
                config_cnn="koshkina_cnn_sam2",
                config_hist="koshkina_hist8_sam2",
                train_seed=s,
                clip_paths=sam2_dev,
                model=model,
                hist8_feats=hist8_sam2_dev if s == 0 else None,
                device=device,
                emb_out_dir=out / "embeddings" / "train" / f"sam2_seed{s}",
            )
            all_full_rows.extend(f_rows)
            all_nburn_rows.extend(n_rows)
            if s == 0:
                sam2_dev_embs = embs
        del dev_sam2_loaded

        # Reference baselines + common_crops on dev
        bf_rows, bn_rows, audits = _score_reference_baselines(
            split="train",
            r02_paths=r02_dev,
            sam2_paths=sam2_dev,
            sam2_embs=sam2_dev_embs,
            features_job=args.features_job,
        )
        all_full_rows.extend(bf_rows)
        all_nburn_rows.extend(bn_rows)
        all_common_audits.extend(audits)

        # Dev-only hockey sanity check (3A)
        if frozen_cfg["approved_scope"].get("hockey_dev_sanity", False):
            h_rows, hockey_summary = _run_hockey_dev_sanity(
                weights_path=args.hockey_weights,
                r02_dev_paths=r02_dev,
                sam2_dev_paths=sam2_dev,
                device=device,
            )
            all_full_rows.extend(h_rows)

        manifest = {
            "git_head": git_head_sha(),
            "koshkina_py_sha256": sha256_file(script_path),
            "checkpoints": {
                k: {"path": str(p), "sha256": sha256_file(p)}
                for k, p in checkpoints.items()
            },
        }
        (out / "checkpoint_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        parity_gaps.update(
            _verify_baseline_parity(pd.DataFrame(all_full_rows), "train")
        )

    # ------------------------------------------------------------------
    # HELD-OUT STAGE (or second half of ALL)
    # ------------------------------------------------------------------
    if args.stage in ("heldout", "all"):
        if args.stage == "heldout":
            assert args.dev_job_dir is not None
            dev_manifest = json.loads(
                (args.dev_job_dir / "checkpoint_manifest.json").read_text()
            )
            checkpoints = {
                k: Path(v["path"]) for k, v in dev_manifest["checkpoints"].items()
            }
            for name, target_list in (
                ("koshkina_per_clip.csv", all_full_rows),
                ("koshkina_nburn.csv", all_nburn_rows),
                ("koshkina_training_log.csv", all_train_logs),
            ):
                prev_csv = args.dev_job_dir / name
                if prev_csv.is_file():
                    target_list.extend(pd.read_csv(prev_csv).to_dict(orient="records"))

        t0 = time.perf_counter()
        r02_test = export_regime_crops(
            exp, "r02", "test", crop_cache, args.features_job, limit=args.limit
        )
        timings["export_r02_test_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        sam2_cropper = make_sam2(exp, audit=False)
        sam2_test = export_regime_crops(
            exp,
            "sam2",
            "test",
            crop_cache,
            args.features_job,
            limit=args.limit,
            sam2_cropper=sam2_cropper,
        )
        timings["export_sam2_test_s"] = time.perf_counter() - t0
        del sam2_cropper
        if device.type == "cuda":
            torch.cuda.empty_cache()

        t0 = time.perf_counter()
        hist8_r02_test = compute_hist8_for_clips(r02_test, args.workers)
        hist8_sam2_test = compute_hist8_for_clips(sam2_test, args.workers)
        timings["hist8_test_s"] = time.perf_counter() - t0

        for s in r02_seeds:
            model = ContrastNN().to(device)
            model.load_state_dict(
                torch.load(
                    checkpoints[f"r02_seed{s}"], map_location=device, weights_only=True
                )
            )
            f_rows, n_rows, _ = _score_embedding_split(
                split="test",
                regime="r02",
                config_cnn="koshkina_cnn_r02",
                config_hist="koshkina_hist8_r02",
                train_seed=s,
                clip_paths=r02_test,
                model=model,
                hist8_feats=hist8_r02_test if s == 0 else None,
                device=device,
                emb_out_dir=out / "embeddings" / "test" / f"r02_seed{s}",
            )
            all_full_rows.extend(f_rows)
            all_nburn_rows.extend(n_rows)

        sam2_test_embs: dict[str, np.ndarray] = {}
        for s in sam2_seeds:
            model = ContrastNN().to(device)
            model.load_state_dict(
                torch.load(
                    checkpoints[f"sam2_seed{s}"], map_location=device, weights_only=True
                )
            )
            f_rows, n_rows, embs = _score_embedding_split(
                split="test",
                regime="sam2",
                config_cnn="koshkina_cnn_sam2",
                config_hist="koshkina_hist8_sam2",
                train_seed=s,
                clip_paths=sam2_test,
                model=model,
                hist8_feats=hist8_sam2_test if s == 0 else None,
                device=device,
                emb_out_dir=out / "embeddings" / "test" / f"sam2_seed{s}",
            )
            all_full_rows.extend(f_rows)
            all_nburn_rows.extend(n_rows)
            if s == 0:
                sam2_test_embs = embs

        bf_rows, bn_rows, audits = _score_reference_baselines(
            split="test",
            r02_paths=r02_test,
            sam2_paths=sam2_test,
            sam2_embs=sam2_test_embs,
            features_job=args.features_job,
        )
        all_full_rows.extend(bf_rows)
        all_nburn_rows.extend(bn_rows)
        all_common_audits.extend(audits)
        parity_gaps.update(_verify_baseline_parity(pd.DataFrame(all_full_rows), "test"))

    # ------------------------------------------------------------------
    # Save outputs, paired statistics, and provenance
    # ------------------------------------------------------------------
    per_clip_df = pd.DataFrame(all_full_rows).sort_values(
        ["split", "clip", "config", "unit", "train_seed", "kmeans_seed"]
    )
    nburn_df = pd.DataFrame(all_nburn_rows).sort_values(
        ["split", "clip", "config", "train_seed", "n_burn"]
    )
    train_log_df = pd.DataFrame(all_train_logs)

    per_clip_df.to_csv(out / "koshkina_per_clip.csv", index=False)
    nburn_df.to_csv(out / "koshkina_nburn.csv", index=False)
    if not train_log_df.empty:
        train_log_df.to_csv(out / "koshkina_training_log.csv", index=False)

    if args.stage in ("heldout", "all"):
        paired_df = compute_paired_statistics(
            per_clip_df, nburn_df, frozen_cfg, split="test"
        )
        paired_df.to_csv(
            out / "koshkina_paired_tests.csv", index=False, float_format="%.8g"
        )
        print("\n=== HELD-OUT PAIRED TESTS (K1..K6 + KD1..KD9) ===", flush=True)
        print(paired_df.round(4).to_string(index=False), flush=True)

    timings["total_wall_s"] = time.perf_counter() - t_start
    provenance = {
        "stage": args.stage,
        "git_head": git_head_sha(),
        "tactifoot_git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=resolve_tactifoot_research(), text=True
        ).strip(),
        "frozen_config_sha256": sha256_file(args.frozen_config),
        "koshkina_py_sha256": sha256_file(script_path),
        "gate": gate_info,
        "upstream_commit": frozen_cfg["reference"]["upstream_commit"],
        "env": _env_metadata(device),
        "checkpoints": {
            k: {"path": str(p), "sha256": sha256_file(p)}
            for k, p in checkpoints.items()
        },
        "training_meta": train_meta,
        "hockey_dev_sanity": hockey_summary,
        "parity_gaps_vs_per_clip_csv": parity_gaps,
        "common_crops_summary": (
            pd.DataFrame(all_common_audits)
            .groupby("split")[
                [
                    "crops_r02",
                    "crops_sam2",
                    "crops_common",
                    "dropped_r02",
                    "dropped_sam2",
                    "tracks_r02",
                    "tracks_sam2",
                    "tracks_common",
                ]
            ]
            .sum()
            .to_dict(orient="index")
            if all_common_audits
            else {}
        ),
        "timings_s": timings,
    }
    (out / "koshkina_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )

    crop0 = per_clip_df[
        per_clip_df["unit"].eq("crop")
        & per_clip_df["train_seed"].eq(0)
        & per_clip_df["kmeans_seed"].eq(0)
    ]
    summary = crop0.groupby(["split", "config"])["accuracy"].mean().round(4)
    print("\n=== CROP SUMMARY (train_seed=0, kmeans_seed=0) ===", flush=True)
    print(summary.to_string(), flush=True)
    print(f"done in {timings['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

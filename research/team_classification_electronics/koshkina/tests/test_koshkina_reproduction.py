"""Unit tests for the clean-room Koshkina et al. (CVPRW 2021) reproduction helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import koshkina  # noqa: E402


def test_contrastnn_architecture_and_state_dict_keys() -> None:
    model = koshkina.ContrastNN()
    expected = {
        "conv1.weight",
        "conv1.bias",
        "conv2.weight",
        "conv2.bias",
        "conv3.weight",
        "conv3.bias",
        "l1.weight",
        "l1.bias",
        "l2.weight",
        "l2.bias",
    }
    assert set(model.state_dict().keys()) == expected
    x = torch.zeros((2, 3, 128, 64), dtype=torch.float32)
    out = model(x)
    assert out.shape == (2, 1024)
    assert torch.allclose(out, model.encode(x))


def test_preprocess_crop_shape_and_minmax() -> None:
    rng = np.random.default_rng(0)
    raw = rng.integers(30, 120, size=(50, 20, 3), dtype=np.uint8)
    proc = koshkina.preprocess_crop(raw)
    assert proc.shape == (128, 64, 3)
    assert proc.dtype == np.uint8
    assert int(proc.min()) == 0
    assert int(proc.max()) == 255

    # Constant crop must not produce NaNs or crash
    const = np.full((12, 8, 3), 42, dtype=np.uint8)
    proc_const = koshkina.preprocess_crop(const)
    assert proc_const.shape == (128, 64, 3)
    assert proc_const.dtype == np.uint8


def test_hist8_excludes_black_and_handles_all_black() -> None:
    all_black = np.zeros((16, 16, 3), dtype=np.uint8)
    h_black = koshkina.hist8_single(all_black)
    assert h_black.shape == (24,)
    assert np.all(h_black == 0.0)
    assert np.all(np.isfinite(h_black))

    img = np.zeros((16, 16, 3), dtype=np.uint8)
    img[4:12, 4:12, 0] = 50
    img[4:12, 4:12, 1] = 150
    img[4:12, 4:12, 2] = 250
    h = koshkina.hist8_single(img)
    assert h.shape == (24,)
    for ch in range(3):
        assert np.isclose(h[ch * 8 : (ch + 1) * 8].sum(), 1.0, atol=1e-6)


def test_soft_clustering_weights_fourth_power_and_zero_dist() -> None:
    centers = np.array([[0.0, 0.0], [3.0, 0.0]], dtype=np.float64)
    # Point at x=1.0 -> d0=1, d1=2 -> d0^4=1, d1^4=16 -> p0=16/17, p1=1/17
    pts = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    w = koshkina.soft_clustering_weights(pts, centers)
    assert np.isclose(w[0, 0], 16.0 / 17.0, atol=1e-9)
    assert np.isclose(w[0, 1], 1.0 / 17.0, atol=1e-9)
    # Exact centroid coincidence guarded by eps (no NaN/Inf)
    assert np.all(np.isfinite(w[1]))
    assert w[1, 0] > 0.999999


def test_split_dev_clips_matches_45_12_stratification() -> None:
    clip_games = {}
    for g, count in ((4, 18), (6, 19), (9, 20)):
        for i in range(count):
            clip_games[f"SNMOT-{g:02d}{i:02d}"] = g
    train_clips, val_clips = koshkina.split_dev_clips(clip_games, val_per_match=4)
    assert len(train_clips) == 45
    assert len(val_clips) == 12
    assert set(train_clips).isdisjoint(val_clips)
    for g in (4, 6, 9):
        assert sum(clip_games[c] == g for c in val_clips) == 4


def test_mine_clip_triplets_and_degeneracy_guard() -> None:
    rng = np.random.default_rng(42)
    c0 = rng.normal(loc=0.0, scale=0.05, size=(20, 4))
    c1 = rng.normal(loc=5.0, scale=0.05, size=(20, 4))
    feats = np.vstack([c0, c1]).astype(np.float32)
    gk = np.zeros(40, dtype=bool)
    gk[0] = True
    triplets, st = koshkina.mine_clip_triplets(feats, gk, offset=100, seed=0)
    assert st["skipped"] == 0
    assert len(triplets) == 20  # 10 from cluster 0 + 10 from cluster 1
    assert triplets.min() >= 100
    assert triplets.max() < 140
    # Anchor and positive are always distinct
    assert np.all(triplets[:, 0] != triplets[:, 1])

    # Degenerate all-identical features must skip cleanly
    flat = np.ones((10, 4), dtype=np.float32)
    t_deg, st_deg = koshkina.mine_clip_triplets(
        flat, np.zeros(10, dtype=bool), offset=0, seed=0
    )
    assert len(t_deg) == 0
    assert st_deg["skipped"] == 1


def test_triplet_dataset_grayscale_and_deterministic_val() -> None:
    imgs = np.zeros((6, 128, 64, 3), dtype=np.uint8)
    imgs[:, :, :, 0] = 20
    imgs[:, :, :, 1] = 100
    imgs[:, :, :, 2] = 220
    triplets = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)

    val_ds = koshkina.TripletIndexDataset(imgs, triplets, augment=False)
    a1, p1, n1 = val_ds[0]
    a2, p2, n2 = val_ds[0]
    assert torch.equal(a1, a2) and torch.equal(p1, p2) and torch.equal(n1, n2)
    # Val stays colour (channels differ)
    assert not torch.allclose(a1[0], a1[2])

    tr_ds = koshkina.TripletIndexDataset(
        imgs, triplets, augment=True, grayscale_prob=1.0, flip_prob=0.0, seed=0
    )
    ta, tp, tn = tr_ds[0]
    # All 3 images converted to 3-channel grayscale together
    for t in (ta, tp, tn):
        assert torch.allclose(t[0], t[1])
        assert torch.allclose(t[1], t[2])


def test_gk_outfield_accuracy_inherits_clip_swap() -> None:
    # Outfield predictions are inverted (0->1, 1->0) so clip swap flips everything.
    # Goalkeeper (index 0) happened to match raw pred before flip, so AFTER clip swap it is WRONG (0.0).
    truth = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    pred = np.array([0, 1, 1, 1, 0, 0, 0, 0])
    gk = np.array([True, False, False, False, False, False, False, False])
    gk_acc, out_acc = koshkina.gk_outfield_accuracy(truth, pred, gk)
    assert gk_acc == 0.0
    assert out_acc == 1.0


def test_score_clip_nburn_symmetry_and_feature_collapse() -> None:
    # Build 2 burn-in crops on frame 1 + 10 tail crops on frame 251
    frames = np.array([1, 1] + [251] * 10, dtype=np.int32)
    y = np.array([0, 1] + [0] * 5 + [1] * 5, dtype=int)
    tracks = np.arange(12, dtype=int)
    data = {"y": y, "frame": frames, "track": tracks}

    # Well-separated features
    x_good = np.where(y[:, None] == 0, -5.0, 5.0).astype(np.float32) * np.ones(
        (12, 4), dtype=np.float32
    )
    rows_good = koshkina.score_clip_nburn(
        split="test",
        game=7,
        clip="SNMOT-116",
        config="baseline",
        train_seed=0,
        data=data,
        x=x_good,
        burn_grid=(1,),
    )
    assert rows_good[0]["effective_burn_frames"] == 1
    assert rows_good[0]["feature_collapse"] is False
    assert rows_good[0]["accuracy"] == 1.0

    # Collapsed features on frame 1 (identical vectors) must NOT expand burn-in
    x_bad = x_good.copy()
    x_bad[0] = 0.0
    x_bad[1] = 0.0
    rows_bad = koshkina.score_clip_nburn(
        split="test",
        game=7,
        clip="SNMOT-116",
        config="koshkina_cnn_r02",
        train_seed=0,
        data=data,
        x=x_bad,
        burn_grid=(1,),
    )
    assert rows_bad[0]["effective_burn_frames"] == 1
    assert rows_bad[0]["feature_collapse"] is True
    assert rows_bad[0]["accuracy"] == 0.5


def test_verify_frozen_gate_blocks_missing_and_bad_checkpoint(tmp_path: Path) -> None:
    script = REPO_DIR / "koshkina.py"
    with pytest.raises(RuntimeError, match="frozen config missing"):
        koshkina.verify_frozen_gate(
            tmp_path / "missing.json", script, allow_dirty_dry_run=True
        )

    frozen = REPO_DIR / "koshkina_frozen.json"
    ckpt = tmp_path / "fake.pt"
    ckpt.write_bytes(b"weights-v1")
    manifest = tmp_path / "checkpoint_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "koshkina_py_sha256": koshkina.sha256_file(script),
                "checkpoints": {"r02_seed0": {"path": str(ckpt), "sha256": "0" * 64}},
            }
        )
    )
    with pytest.raises(RuntimeError, match="checkpoint mismatch"):
        koshkina.verify_frozen_gate(
            frozen, script, dev_manifest_path=manifest, allow_dirty_dry_run=True
        )


def test_compute_paired_statistics_k5_nominal_only() -> None:
    frozen = json.loads((REPO_DIR / "koshkina_frozen.json").read_text())
    # Keep only K1 and K5 for a focused synthetic check
    mini_frozen = {
        "comparisons": [c for c in frozen["comparisons"] if c["id"] in ("K1", "K5")],
        "descriptive_comparisons": [],
    }
    full_rows, nburn_rows = [], []
    for i, g in enumerate([7, 7, 8, 8, 11, 11]):
        clip = f"SNMOT-1{i:02d}"
        for cfg, acc in (("baseline", 0.90), ("koshkina_cnn_r02", 0.80)):
            full_rows.append(
                {
                    "split": "test",
                    "game": g,
                    "clip": clip,
                    "config": cfg,
                    "unit": "crop",
                    "train_seed": 0,
                    "kmeans_seed": 0,
                    "accuracy": acc,
                }
            )
            # Clip 0 had fallback (effective_burn_frames=2) -> must be excluded from nominal K5!
            nburn_rows.append(
                {
                    "split": "test",
                    "game": g,
                    "clip": clip,
                    "config": cfg,
                    "train_seed": 0,
                    "n_burn": 1,
                    "accuracy": acc,
                    "effective_burn_frames": 2 if i == 0 else 1,
                }
            )
    res = koshkina.compute_paired_statistics(
        pd.DataFrame(full_rows), pd.DataFrame(nburn_rows), mini_frozen, split="test"
    )
    k1 = res[res["id"].eq("K1")].iloc[0]
    k5 = res[res["id"].eq("K5")].iloc[0]
    assert k1["clips"] == 6
    assert k5["clips"] == 5  # clip 0 excluded from strict nominal n_burn=1
    assert np.isclose(k1["diff"], 0.10, atol=1e-9)
    assert np.isfinite(k1["p_holm"]) and np.isfinite(k5["p_holm"])

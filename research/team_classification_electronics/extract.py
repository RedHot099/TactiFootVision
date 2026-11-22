"""Feature extraction, reproduction gate and timing for the Electronics revision."""

from __future__ import annotations

import configparser
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from january import CACHE, SPLITS, Clip, experiment_args, make_sam2, usable

BACKENDS = "clip,siglip,resnet16"
FIRST_OF_MATCH = ("SNMOT-060", "SNMOT-097", "SNMOT-151")
TIMED = ("SNMOT-060", "SNMOT-061", "SNMOT-097", "SNMOT-098", "SNMOT-151", "SNMOT-152")


def game_id(seq_dir: Path) -> int:
    info = configparser.ConfigParser(strict=False)
    info.read(seq_dir / "gameinfo.ini")
    return int(info["Sequence"]["gameID"])


def track_roles(seq_dir: Path) -> dict[int, str]:
    info = configparser.ConfigParser(strict=False)
    info.read(seq_dir / "gameinfo.ini")
    roles = {}
    for key, value in info["Sequence"].items():
        if key.startswith("trackletid_"):
            text = value.lower().strip()
            known = ("player", "goalkeeper", "referee", "ball")
            roles[int(key.split("_")[1])] = next((r for r in known if text.startswith(r)), "other")
    return roles


def sample_flow(clip: Clip, centre: dict) -> dict:
    """Count what each stage keeps, from annotation rows to crops in the analysis."""
    exp, gt = clip.exp, clip.gt
    roles = track_roles(clip.dir)
    role = gt["track_id"].map(roles).fillna("unlabelled")
    sampled = gt["frame"].isin(set(clip.frames))
    row = {
        "clip": clip.meta.name,
        "game": game_id(clip.dir),
        "seq_length": clip.meta.num_frames,
        "annotated_frames": int(gt["frame"].nunique()),
        "sampled_frames": len(clip.frames),
        "last_sampled_frame": max(clip.frames),
    }
    for name in ("player", "goalkeeper", "referee", "ball", "other", "unlabelled"):
        row[f"boxes_{name}"] = int((role == name).sum())
        row[f"sampled_{name}"] = int(((role == name) & sampled).sum())
    team = gt[sampled & gt["track_id"].isin(clip.teams)]
    row["sampled_team"] = len(team)
    row["tracks_team"] = len(clip.teams)
    height, width = exp.cv2.imread(str(clip.meta.image_dir / "000001.jpg")).shape[:2]
    reasons = Counter()
    for box in team.itertuples():
        clamped = exp.clamp_box(box.x, box.y, box.w, box.h, width, height)
        if clamped is None:
            reasons["degenerate"] += 1
            continue
        x1, y1, x2, y2 = exp.center_shrink_box(*clamped, width, height, 0.2)
        if min(x2 - x1, y2 - y1) < 4:
            reasons["too_small_at_0.2"] += 1
        elif (x1, y1, x2, y2) == clamped:
            reasons["full_box_fallback_at_0.2"] += 1
    for name in ("degenerate", "too_small_at_0.2", "full_box_fallback_at_0.2"):
        row[name] = reasons[name]
    for ratio, (crops, _, infos) in centre.items():
        kept = [i for c, i in zip(crops, infos) if usable(c)]
        row[f"crops_{ratio}"] = len(kept)
        row[f"tracks_{ratio}"] = len({i.player_id for i in kept})
        row[f"goalkeeper_crops_{ratio}"] = sum(roles.get(int(i.player_id)) == "goalkeeper" for i in kept)
    return row


def compare_with_cache(out: Path, clip: str) -> list[dict]:
    from analysis import cluster_accuracy

    result = []
    for backend in BACKENDS.split(","):
        rel = f"rgb/crop_0.2/{backend}/{clip.lower()}.npz"
        new, old = np.load(out / rel), np.load(CACHE / rel)
        same = all(np.array_equal(new[k], old[k]) for k in ("labels", "frame_index", "player_id"))
        row = {"clip": clip, "backend": backend, "same_index": same, "n_new": len(new["labels"]), "n_cache": len(old["labels"])}
        if same:
            x, z = new["features"], old["features"]
            row["hist_max_abs"] = float(np.abs(x[:, -96:] - z[:, -96:]).max())
            row["embedding_rel_l2"] = float(
                np.median(np.linalg.norm(x[:, :-96] - z[:, :-96], axis=1) / np.linalg.norm(z[:, :-96], axis=1))
            )
            row["accuracy_new"] = cluster_accuracy(x, new["labels"])
            row["accuracy_cache"] = cluster_accuracy(z, old["labels"])
        result.append(row)
    return result


def check_gate(rows: list[dict]) -> None:
    table = pd.DataFrame(rows)
    if not table["same_index"].all():
        raise RuntimeError("crop index differs from the cache; the test split stays untouched")
    gap = table.groupby("backend")[["accuracy_new", "accuracy_cache"]].mean().diff(axis=1)["accuracy_cache"].abs()
    if gap.max() > 0.002 or table["hist_max_abs"].max() > 0.05:
        raise RuntimeError(f"features do not reproduce the cache ({gap.to_dict()}); the test split stays untouched")


def extract_split(exp, split: str, out: Path, report: Path, limit: int | None = None) -> None:
    dirs = sorted(p for p in (SPLITS / split).iterdir() if (p / "seqinfo.ini").is_file())[:limit]
    second = 0.9 if split == "train" else 1.0
    main_args = experiment_args(exp, out, BACKENDS)
    clip_args = experiment_args(exp, out, "clip")
    sam2 = make_sam2(exp)
    flow, reproduction, masks = [], [], []
    for seq_dir in dirs:
        started = time.time()
        clip = Clip(exp, seq_dir, main_args)
        centre = clip.center([0.2, second])
        flow.append(sample_flow(clip, centre))
        if not clip.save(centre[0.2], 0.2):
            raise RuntimeError(f"no result for {seq_dir.name}")
        if split == "train":
            reproduction += compare_with_cache(out, seq_dir.name)
        clip.args = clip_args
        if not clip.save(centre[second], second):
            raise RuntimeError(f"no result for {seq_dir.name} at r={second}")

        sam2.reset(keep_january_histograms=split == "train" and seq_dir.name in FIRST_OF_MATCH)
        masked = clip.masked("sam2_mask", sam2)
        if not clip.save(masked, 1.0, "sam2_mask"):
            raise RuntimeError(f"no SAM2 result for {seq_dir.name}")
        row = {
            "clip": seq_dir.name,
            "game": game_id(seq_dir),
            "prompts": len(masked[0]),
            "failed_corrected": sam2.failed["corrected"],
            "failed_january": sam2.failed["january"],
            "kept_corrected": sum(usable(c) for c in masked[0]),
            "kept_january": sam2.january_kept,
            "inside_box_corrected": float(np.median(sam2.inside[True])) if sam2.inside[True] else np.nan,
            "inside_box_january": float(np.median(sam2.inside[False])) if sam2.inside[False] else np.nan,
        }
        if split == "train":
            old = np.load(CACHE / f"rgb/sam2_mask/clip/{seq_dir.name.lower()}.npz")["features"]
            row["kept_cache"] = len(old)
            if sam2.january_hist:
                replay = np.concatenate(sam2.january_hist)
                row["january_replay_hist_median_abs"] = (
                    float(np.median(np.abs(replay - old[:, -96:]))) if len(replay) == len(old) else np.nan
                )
        masks.append(row)

        pd.DataFrame(flow).to_csv(report / f"sample_flow_{split}.csv", index=False)
        pd.DataFrame(masks).to_csv(report / f"sam2_masks_{split}.csv", index=False)
        if reproduction:
            pd.DataFrame(reproduction).to_csv(report / "reproduction.csv", index=False)
            if len(flow) == 1:
                check_first = pd.DataFrame(reproduction)
                if not check_first["same_index"].all():
                    raise RuntimeError("the first clip does not match the cached crop index")
        print(f"{split} {seq_dir.name} {time.time() - started:.0f}s", flush=True)
    if split == "train":
        check_gate(reproduction)


def _timed(fn):
    start = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - start


def time_stages(exp, report: Path, scratch: Path) -> None:
    """Sequential wall-clock time per stage on two clips of each development match."""
    import analysis

    args = experiment_args(exp, scratch, BACKENDS)
    clip_model = exp.get_embedder("clip")
    siglip_model = exp.get_embedder("siglip")
    resnet_model = exp.get_embedder("resnet", resnet_batch_size=16)
    sam2 = make_sam2(exp, audit=False)

    warm = Clip(exp, SPLITS / "train" / TIMED[0], args)
    warm.frames = warm.frames[:3]
    crops = warm.center([0.2])[0.2][0]
    crops = [c for c in crops if usable(c)]
    clip_model.embed(crops)
    siglip_model._extract_features(crops)
    resnet_model._extract_features(crops)
    warm.masked("sam2_mask", sam2)
    analysis.warm_up()

    rows = []
    for name in TIMED:
        clip = Clip(exp, SPLITS / "train" / name, args)
        _, decode = _timed(
            lambda: [exp.cv2.imread(str(clip.meta.image_dir / f"{f:06d}.jpg")).shape for f in clip.frames]
        )
        data, centre = _timed(lambda: clip.center([0.2])[0.2])
        crops = [c for c in data[0] if usable(c)]
        hist, t_hist = _timed(lambda: exp.compute_color_hist_features(crops, "rgb", 32, 1.0))
        emb, t_clip = _timed(lambda: clip_model.embed(crops))
        sig, t_siglip = _timed(lambda: siglip_model._extract_features(crops))
        res, t_resnet = _timed(lambda: resnet_model._extract_features(crops))
        _, t_grabcut = _timed(lambda: clip.masked("opencv_mask"))
        _, t_sam2 = _timed(lambda: clip.masked("sam2_mask", sam2))
        x = np.concatenate([emb, hist], axis=1)
        seconds = {
            "frame_decoding": decode,
            "centre_crop_with_decoding": centre,
            "grabcut_with_decoding": t_grabcut,
            "sam2_with_decoding": t_sam2,
            "rgb_histogram": t_hist,
            "clip_embedding": t_clip,
            "siglip_embedding": t_siglip,
            "resnet18_embedding": t_resnet,
            "kmeans_clip_rgb": _timed(lambda: analysis.kmeans(x))[1],
            "kmeans_siglip_rgb": _timed(lambda: analysis.kmeans(np.concatenate([sig, hist], axis=1)))[1],
            "kmeans_resnet18_rgb": _timed(lambda: analysis.kmeans(np.concatenate([res, hist], axis=1)))[1],
            "kmeans_histogram": _timed(lambda: analysis.kmeans(hist))[1],
            "standardised_histogram_kmeans": _timed(lambda: analysis.kmeans(analysis.zscore(hist)))[1],
            "umap28": _timed(lambda: analysis.umap_fit(x, 28))[1],
            "gae_training": _timed(lambda: analysis.gae(x))[1],
            "gmm": _timed(lambda: analysis.gmm(analysis.zscore(analysis.l2(x))))[1],
        }
        rows += [{"clip": name, "stage": k, "seconds": v, "crops": len(crops)} for k, v in seconds.items()]
        pd.DataFrame(rows).to_csv(report / "timing.csv", index=False)
        print(f"timed {name}", flush=True)

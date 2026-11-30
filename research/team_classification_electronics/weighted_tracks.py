# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.1.1", "scipy==1.16.2", "scikit-learn==1.5.2", "pandas==2.3.3", "torch==2.6.0"]
# ///
"""Reviewer question: does weighting crops by fuzzy c-means or GMM confidence help the track mean?

Development clips only. For each clip, memberships of the paper's fuzzy c-means (baseline vectors) and
posteriors of the paper's GMM (z-scored L2 vectors) give the ambiguity U = 1 - |mu_1 - mu_2| of every crop.
The track vector is the mean of its crop vectors weighted by 1 - U (or (1 - U)^2); k-means on the track
vectors is scored like the "mean" unit of analysis.py. Results are CSV files in $TF_OUT.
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

import argparse  # noqa: E402
import multiprocessing  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.mixture import GaussianMixture  # noqa: E402

HERE = Path(__file__).resolve().parent
REPORT = HERE / "reporting" / "cache" / "electronics_revision"
FEATURES = Path("/home/kuba/tactifoot-jobs/1122-184301-2997d59/out/features/train")
VARIANTS = ("mean", "fcm_w1", "fcm_w2", "gmm_w1", "gmm_w2")
BINS = (("U<0.5", 0.0, 0.5), ("0.5<=U<0.9", 0.5, 0.9), ("U>=0.9", 0.9, 1.0 + 1e-9))
QUANTILES = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)


def posteriors(x) -> np.ndarray:
    """Posteriors (crops x 2) of the paper's GMM; same settings as analysis.gmm."""
    model = GaussianMixture(n_components=2, covariance_type="diag", n_init=5, random_state=0, reg_covar=1e-6)
    return model.fit(x).predict_proba(x)


def track_mean(data: dict, vectors, weights) -> tuple[float, int, int]:
    """Track-level accuracy of k-means on weighted track means, scored like unit_scores "mean"."""
    from analysis import kmeans, swap_accuracy

    track, frame, y = data["track"], data["frame"], data["y"]
    tracks, inverse, size = np.unique(track, return_inverse=True, return_counts=True)
    order = np.lexsort((frame, inverse))
    truth = y[order[np.r_[0, np.cumsum(size)[:-1]]]]
    total = np.zeros((len(tracks), vectors.shape[1]), dtype=np.float64)
    np.add.at(total, inverse, weights[:, None] * vectors)
    mass = np.bincount(inverse, weights=weights, minlength=len(tracks))
    plain = np.zeros_like(total)
    np.add.at(plain, inverse, vectors)
    empty = mass < 1e-12
    mean = np.where(
        empty[:, None],
        plain / size[:, None],
        total / np.where(empty, 1.0, mass)[:, None],
    )
    return (
        swap_accuracy(truth, kmeans(mean.astype(np.float32))),
        len(tracks),
        int(empty.sum()),
    )


def crop_errors(y, pred) -> np.ndarray:
    """Wrong crop-level assignments after the optimal label swap of the clip."""
    wrong = pred != y
    return ~wrong if wrong.mean() > 0.5 else wrong


def analyse_clip(
    job: tuple[str, int, str],
) -> tuple[list[dict], list[dict], dict[str, np.ndarray]]:
    clip, game, root = job
    from analysis import january_memberships, l2, load, unit_scores, zscore

    data = load(Path(root) / f"rgb/crop_0.2/clip/{clip.lower()}.npz")
    x, y = data["x"], data["y"]
    probabilities = {
        "fcm": january_memberships(x, 75).T,
        "gmm": posteriors(zscore(l2(x))),
    }
    ambiguity = {name: 1.0 - np.abs(p[:, 0] - p[:, 1]) for name, p in probabilities.items()}
    weights = {"mean": np.ones(len(x))}
    for name, u in ambiguity.items():
        weights[f"{name}_w1"] = 1.0 - u
        weights[f"{name}_w2"] = (1.0 - u) ** 2

    from analysis import kmeans

    reference = unit_scores(data, kmeans(x), x)["mean"]["accuracy"]
    scores, crops = [], []
    for variant in VARIANTS:
        accuracy, n, fallback = track_mean(data, x, weights[variant])
        if variant == "mean" and accuracy != reference:
            raise ValueError(f"{clip}: plain mean {accuracy} differs from analysis.py {reference}")
        scores.append(
            {
                "split": "train",
                "game": game,
                "clip": clip,
                "config": variant,
                "unit": "mean",
                "seed": 0,
                "accuracy": accuracy,
                "n": n,
                "fallback_tracks": fallback,
                "weight_cv": float(weights[variant].std() / max(weights[variant].mean(), 1e-300)),
            }
        )
    for name, u in ambiguity.items():
        wrong = crop_errors(y, probabilities[name].argmax(1))
        lowest = u >= np.quantile(u, 0.9)
        groups = [(label, (u >= low) & (u < high)) for label, low, high in BINS]
        groups += [
            ("highest 10% U of clip", lowest),
            ("all", np.ones(len(u), dtype=bool)),
        ]
        for label, mask in groups:
            crops.append(
                {
                    "game": game,
                    "clip": clip,
                    "method": name,
                    "group": label,
                    "crops": int(mask.sum()),
                    "wrong": int(wrong[mask].sum()),
                }
            )
    return scores, crops, ambiguity


def summarise(table: pd.DataFrame, crops: pd.DataFrame, ambiguity: dict[str, np.ndarray]) -> pd.DataFrame:
    sys.path.insert(0, str(HERE / "reporting"))
    from electronics_revision_analyses import compare

    rows = []
    for variant in VARIANTS:
        part = table[table.config.eq(variant)]
        row = {
            "kind": "accuracy",
            "variant": variant,
            "mean": part.accuracy.mean(),
            "clips": len(part),
            "median_weight_cv": part.weight_cv.median(),
            "fallback_tracks": part.fallback_tracks.sum(),
        }
        row.update({f"match_{g}": v for g, v in part.groupby("game").accuracy.mean().items()})
        rows.append(row)
    for variant in VARIANTS[1:]:
        result = compare(table, "train", variant, "mean", "mean", "mean")
        rows.append(
            {
                "kind": "diff_vs_mean_pp",
                "variant": variant,
                "mean": 100 * result["diff"],
                "ci_low": 100 * result["ci_low"],
                "ci_high": 100 * result["ci_high"],
                "wins": result["wins"],
                "ties": result["ties"],
                "losses": result["losses"],
                "p": result["p"],
                **{k.replace("diff_", ""): 100 * v for k, v in result.items() if k.startswith("diff_match_")},
            }
        )
    for name, u in ambiguity.items():
        row = {
            "kind": "ambiguity",
            "variant": name,
            "mean": float(u.mean()),
            "crops": len(u),
            "share_u_gt_0.9": float((u > 0.9).mean()),
            "share_u_gt_0.99": float((u > 0.99).mean()),
            "share_u_lt_0.1": float((u < 0.1).mean()),
        }
        row.update({f"q{q:g}": float(np.quantile(u, q)) for q in QUANTILES})
        rows.append(row)
    pooled = crops.groupby(["method", "group"])[["crops", "wrong"]].sum().reset_index()
    for item in pooled.itertuples():
        rows.append(
            {
                "kind": "crop_error",
                "variant": item.method,
                "group": item.group,
                "crops": item.crops,
                "wrong": item.wrong,
                "mean": item.wrong / item.crops if item.crops else np.nan,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features",
        type=Path,
        default=FEATURES,
        help="development features of job 1122-184301",
    )
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    out = Path(os.environ.get("TF_OUT", "."))

    reference = pd.read_csv(REPORT / "per_clip.csv")
    development = reference[reference.split.eq("train")].drop_duplicates("clip").sort_values("clip")
    jobs = [(row.clip, int(row.game), str(args.features)) for row in development.itertuples()][: args.limit]
    scores, crops, ambiguity = [], [], {"fcm": [], "gmm": []}
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for done, (clip_scores, clip_crops, clip_u) in enumerate(pool.map(analyse_clip, jobs), 1):
            scores += clip_scores
            crops += clip_crops
            for name, u in clip_u.items():
                ambiguity[name].append(u)
            print(f"analysed {done}/{len(jobs)} {clip_scores[0]['clip']}", flush=True)
    table, crop_table = pd.DataFrame(scores), pd.DataFrame(crops)
    published = reference[reference.split.eq("train") & reference.config.eq("baseline") & reference.unit.eq("mean")]
    check = table[table.config.eq("mean")].merge(published[["clip", "accuracy"]], on="clip", suffixes=("", "_paper"))
    gap = (check.accuracy - check.accuracy_paper).abs()
    print(
        f"plain mean vs per_clip.csv: {len(check)} clips, largest gap {gap.max():.2e}",
        flush=True,
    )
    table.to_csv(out / "weighted_tracks.csv", index=False)
    crop_table.to_csv(out / "weighted_tracks_crops.csv", index=False)
    summary = summarise(table, crop_table, {k: np.concatenate(v) for k, v in ambiguity.items()})
    summary.to_csv(out / "weighted_tracks_summary.csv", index=False, float_format="%.6f")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

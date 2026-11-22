"""Statistics of the Electronics revision (November 2026).

Input: cache/electronics_revision/per_clip.csv and frozen_configurations.json, written by
tactifoot_vision branch research/team-classification-electronics.
Output: summary, per-match, paired-test and seed tables beside the input.

    uv run --no-project --with numpy==2.1.1 --with pandas==2.3.3 --with scipy==1.16.2 \
        python electronics_revision_analyses.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache" / "electronics_revision"
RESAMPLES = 10_000

# (id, a, unit of a, b, unit of b); every difference is a minus b.
DEVELOPMENT = [
    ("D1", "baseline", "crop", "baseline_hue", "crop"),
    ("D2", "hist_rgb", "crop", "clip_only", "crop"),
    ("D3", "siglip_rgb", "crop", "baseline", "crop"),
    ("D4", "siglip_rgb", "crop", "hist_rgb", "crop"),
    ("D5", "siglip_rgb", "crop", "std_hist_rgb", "crop"),
    ("D6", "std_siglip_rgb", "crop", "std_hist_rgb", "crop"),
    ("D7", "umap28", "crop", "baseline", "crop"),
    ("D8", "baseline", "mean", "baseline", "vote"),
    ("D9", "gae_gmm", "crop", "gmm", "crop"),
    ("D10", "baseline", "crop", "crop_1.0", "crop"),
    ("D11", "baseline", "crop", "sam2", "crop"),
    ("D12", "siglip_rgb", "mean", "std_hist_rgb", "mean"),
]
# Differences reported with an interval only.
DESCRIPTIVE = [
    ("siglip_rgb", "mean", "siglip_rgb", "vote"),
    ("resnet_rgb", "mean", "resnet_rgb", "vote"),
    ("hist_rgb", "mean", "hist_rgb", "vote"),
    ("std_hist_rgb", "mean", "std_hist_rgb", "vote"),
    ("baseline", "vote", "baseline", "track_crop"),
    ("gmm", "crop", "kmeans_same_input", "crop"),
    ("gae_kmeans", "crop", "kmeans_same_input", "crop"),
    ("gae_gmm", "crop", "gae_kmeans", "crop"),
    ("gae_gmm", "crop", "graph_smoothing_gmm", "crop"),
    ("graph_smoothing_gmm", "crop", "gmm", "crop"),
    ("sam2", "crop", "crop_1.0", "crop"),
    ("grabcut", "crop", "crop_1.0", "crop"),
    ("common_crop_1.0_baseline", "crop", "common_crop_1.0", "crop"),
    ("common_sam2_baseline", "crop", "common_sam2", "crop"),
]


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[index]))
        adjusted[index] = running
    return adjusted


def scores(table: pd.DataFrame, split: str, config: str, unit: str) -> pd.Series:
    keep = table.split.eq(split) & table.config.eq(config) & table.unit.eq(unit) & table.seed.eq(0)
    return table[keep].set_index(["game", "clip"]).accuracy.sort_index()


def interval(d: pd.Series) -> tuple[float, float]:
    """Bootstrap of clips within match, percentile 95 %."""
    rng = np.random.default_rng(0)
    total = np.zeros(RESAMPLES)
    for _, part in d.groupby(level="game"):
        values = part.to_numpy()
        total += values[rng.integers(0, len(values), size=(RESAMPLES, len(values)))].sum(axis=1)
    low, high = np.quantile(total / len(d), [0.025, 0.975])
    return float(low), float(high)


def compare(table: pd.DataFrame, split: str, a: str, a_unit: str, b: str, b_unit: str) -> dict | None:
    left, right = scores(table, split, a, a_unit), scores(table, split, b, b_unit)
    if left.empty or right.empty:
        return None
    if not left.index.equals(right.index):
        raise ValueError(f"clips differ: {split} {a} {b}")
    d = (left - right).round(12)
    low, high = interval(d)
    row = {
        "split": split, "a": a, "a_unit": a_unit, "b": b, "b_unit": b_unit, "clips": len(d),
        "mean_a": left.mean(), "mean_b": right.mean(), "diff": d.mean(), "ci_low": low, "ci_high": high,
        "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum()),
        "p": float(stats.wilcoxon(d.to_numpy()).pvalue) if (d != 0).any() else 1.0,
    }
    for game, value in d.groupby(level="game").mean().items():
        row[f"diff_match_{game}"] = value
    return row


def family(table: pd.DataFrame, split: str, plan: list[tuple]) -> pd.DataFrame:
    rows = [{"id": key, **compare(table, split, a, au, b, bu)} for key, a, au, b, bu in plan]
    result = pd.DataFrame(rows)
    result["p_holm"] = holm(result.p.to_numpy())
    return result


def held_out_plan() -> list[tuple]:
    frozen = json.loads((CACHE / "frozen_configurations.json").read_text())
    plan = []
    for item in frozen["comparisons"]:
        plan.append(
            (item["id"], item["a"], item.get("a_unit", item.get("unit")), item["b"], item.get("b_unit", item.get("unit")))
        )
    return plan


def main() -> None:
    table = pd.read_csv(CACHE / "per_clip.csv")
    extra = CACHE / "per_clip_extra.csv"  # backbone x colour grid, job 1122-225748-031d0e9
    if extra.exists():
        table = pd.concat([table, pd.read_csv(extra)], ignore_index=True)
    first = table[table.seed.eq(0)]
    if first.duplicated(["split", "clip", "config", "unit"]).any():
        raise ValueError("duplicate rows")
    for split, clips in (("train", 57), ("test", 49)):
        if table[table.split.eq(split)]["clip"].nunique() != clips:
            raise ValueError(f"{split}: expected {clips} clips")

    keys = ["split", "config", "unit"]
    summary = first.groupby(keys).agg(
        clips=("clip", "size"), mean=("accuracy", "mean"), sd=("accuracy", "std"), median=("accuracy", "median"),
        lowest=("accuracy", "min"), total=("n", "sum"), vote_ties=("ties", "sum"),
    )
    summary.to_csv(CACHE / "summary.csv", float_format="%.6f")

    match = first.groupby(["split", "game", "config", "unit"]).agg(
        clips=("clip", "size"), mean=("accuracy", "mean"), sd=("accuracy", "std"), total=("n", "sum")
    )
    match.to_csv(CACHE / "per_match.csv", float_format="%.6f")

    last_16 = first[first.split.eq("train") & first["clip"].between("SNMOT-155", "SNMOT-170") & first.unit.eq("crop")]
    last_16.groupby("config").accuracy.agg(["size", "mean", "std"]).to_csv(CACHE / "january_sam2_subset.csv", float_format="%.6f")

    seeds = table[table.unit.eq("crop")].groupby(["split", "config", "seed"]).accuracy.mean().reset_index()
    seeds = seeds[seeds.groupby(["split", "config"]).seed.transform("nunique") > 1]
    seeds.to_csv(CACHE / "seeds.csv", index=False, float_format="%.6f")

    tests = pd.concat([family(table, "train", DEVELOPMENT), family(table, "test", held_out_plan())], ignore_index=True)
    tests.to_csv(CACHE / "paired_tests.csv", index=False, float_format="%.8g")
    extra = [compare(table, split, *item) for split in ("train", "test") for item in DESCRIPTIVE]
    pd.DataFrame([r for r in extra if r]).drop(columns="p").to_csv(
        CACHE / "paired_descriptive.csv", index=False, float_format="%.8g"
    )

    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 30)
    for split in ("train", "test"):
        print(f"\n== {split}")
        print(summary.loc[split]["mean"].unstack("unit").round(4).to_string())
    print(tests.round(4).to_string())


if __name__ == "__main__":
    main()

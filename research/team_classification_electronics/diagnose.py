# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.1.1", "scipy==1.16.2", "scikit-learn==1.5.2", "pandas==2.3.3"]
# ///
"""Why track averaging of the standardized histogram fails on some clips, and the pilot segment ids.

Read-only check after the main job: cluster sizes at track level, and the composition of the smaller cluster.
"""

from __future__ import annotations

import argparse
import configparser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

REPO = Path("/home/kuba/projects/tactifoot_vision")
CACHE = REPO / "results/team_classification/raw/classification/rgb/crop_0.2/clip"
PILOT = REPO / "results/team_classification/numeric/team_classification_metrics.csv"


def goalkeepers(seq: Path) -> set[int]:
    info = configparser.ConfigParser(strict=False)
    info.read(seq / "gameinfo.ini")
    return {
        int(key.split("_")[1])
        for key, value in info["Sequence"].items()
        if key.startswith("trackletid_") and value.lower().strip().startswith("goalkeeper")
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-features", type=Path, required=True)
    args = parser.parse_args()
    roots = {"train": CACHE, "test": args.test_features / "rgb/crop_0.2/clip"}
    rows = []
    for split, root in roots.items():
        for path in sorted(root.glob("snmot-*.npz")):
            data = np.load(path)
            hist = data["features"][:, -96:].astype(np.float32)
            track, truth = data["player_id"].astype(int), data["labels"].astype(int)
            keepers = goalkeepers(REPO / "data/soccernet/tracking/extracted" / split / path.stem.upper())
            for name, x in (("raw", hist), ("standardized", StandardScaler().fit_transform(hist))):
                tracks = np.unique(track)
                mean = np.stack([x[track == t].mean(0) for t in tracks]).astype(np.float32)
                y = np.array([truth[track == t][0] for t in tracks])
                pred = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(mean)
                small = np.bincount(pred, minlength=2).argmin()
                members = tracks[pred == small]
                score = float((y == pred).mean())
                rows.append(
                    {
                        "split": split, "clip": path.stem.upper(), "features": name, "tracks": len(tracks),
                        "smaller_cluster": len(members), "keepers_in_smaller": sum(int(t) in keepers for t in members),
                        "crops_in_smaller": int(np.isin(track, members).sum()), "accuracy": max(score, 1 - score),
                    }
                )
    table = pd.DataFrame(rows)
    failed = table[table.accuracy < 0.6]
    print(failed.round(3).to_csv(index=False))
    print(table.assign(tiny=table.smaller_cluster <= 3).groupby(["split", "features"]).tiny.sum().to_string())
    print("pilot segments:", " ".join(sorted(pd.read_csv(PILOT).sequence.unique())))


if __name__ == "__main__":
    main()

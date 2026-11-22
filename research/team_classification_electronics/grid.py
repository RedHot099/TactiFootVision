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
"""Development scores for the backbone x colour grid of Table 2, from the January cache.

Adds the cells that the one-factor ablation of the main job left out: SigLIP + hue,
ResNet-18 + hue and ResNet-18 without histogram. Same clustering and scoring code as analysis.py.
"""

from __future__ import annotations

import configparser
import os
from pathlib import Path

import pandas as pd

from analysis import kmeans, load, unit_scores
from january import CACHE, SPLITS

HUE = 32
HIST = 96


def game(seq: Path) -> int:
    info = configparser.ConfigParser(strict=False)
    info.read(seq / "gameinfo.ini")
    return int(info["Sequence"]["gameID"])


def main() -> None:
    rows = []
    for seq in sorted(p for p in (SPLITS / "train").iterdir() if (p / "seqinfo.ini").is_file()):
        name = seq.name.lower()
        variants = {
            "siglip_hue": load(CACHE / f"h/crop_0.2/siglip/{name}.npz"),
            "resnet_hue": load(CACHE / f"h/crop_0.2/resnet16/{name}.npz"),
        }
        resnet = load(CACHE / f"rgb/crop_0.2/resnet16/{name}.npz")
        resnet["x"] = resnet["x"][:, :-HIST]
        variants["resnet_only"] = resnet
        for config, data in variants.items():
            assert data["x"].shape[1] in (768 + HUE, 512 + HUE, 512), (config, data["x"].shape)
            pred = kmeans(data["x"])
            for unit, score in unit_scores(data, pred, data["x"]).items():
                rows.append({"split": "train", "game": game(seq), "clip": seq.name, "config": config, "unit": unit, "seed": 0, **score})
        print(seq.name, flush=True)
    out = Path(os.environ.get("TF_OUT", "."))
    pd.DataFrame(rows).to_csv(out / "per_clip_extra.csv", index=False)


if __name__ == "__main__":
    main()

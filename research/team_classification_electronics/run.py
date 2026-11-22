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
"""Electronics revision of the team-classification paper: one job, omarchy only.

Order: development split with the reproduction gate, timing, test split of the frozen
configurations, per-clip scores. Results are small CSV files in $TF_OUT.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def environment(exp, report: Path) -> None:
    import importlib.metadata as metadata

    import torch

    packages = (
        "numpy scipy scikit-learn pandas torch torchvision transformers opencv-python umap-learn numba "
        "pynndescent pillow hydra-core"
    ).split()
    info = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "python": platform.python_version(),
        "packages": {name: metadata.version(name) for name in packages},
        "gpu": torch.cuda.get_device_name(0),
        "cpu": next(
            line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if "model name" in line
        ),
        "models": {
            "clip": getattr(exp.get_embedder("clip").model.config, "_commit_hash", None),
            "siglip": getattr(exp.get_embedder("siglip")._siglip_model.config, "_commit_hash", None),
            "resnet18": "torchvision ResNet18_Weights.DEFAULT (IMAGENET1K_V1)",
            "sam2": "sam2.1_hiera_small.pt",
        },
    }
    (report / "environment.json").write_text(json.dumps(info, indent=1) + "\n")


def analyse(features: Path, report: Path, limit: int | None, workers: int) -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    import pandas as pd

    from analysis import analyse_clip
    from extract import game_id
    from january import CACHE, SPLITS

    jobs = []
    for split in ("train", "test"):
        for seq in sorted(p for p in (SPLITS / split).iterdir() if (p / "seqinfo.ini").is_file())[:limit]:
            jobs.append((split, seq.name, game_id(seq), str(features / split), str(CACHE)))
    rows = []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(analyse_clip, job): job for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            rows += future.result()
            pd.DataFrame(rows).to_csv(report / "per_clip.csv", index=False)
            print(f"analysed {done}/{len(jobs)} {futures[future][1]}", flush=True)
    table = pd.DataFrame(rows).sort_values(["split", "clip", "config", "unit", "seed"])
    table.to_csv(report / "per_clip.csv", index=False)
    crop = table[(table.unit == "crop") & (table.seed == 0)]
    summary = crop.groupby(["split", "config"]).accuracy.mean().round(4)
    main = ("baseline", "siglip_rgb", "hist_rgb", "std_hist_rgb", "crop_1.0", "sam2", "umap28", "gae_gmm")
    metrics = {f"{split} {name}": float(value) for (split, name), value in summary.items() if name in main}
    (report / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="first N clips per split (dry run)")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--features", type=Path, default=None, help="reuse features of an earlier job")
    args = parser.parse_args()

    report = Path(os.environ["TF_OUT"])
    features = args.features or report / "features"
    started = time.time()
    if args.features is None:
        from extract import extract_split, time_stages
        from january import load_experiment

        exp = load_experiment()
        exp.configure_logging("WARNING")
        environment(exp, report)
        extract_split(exp, "train", features / "train", report, args.limit)
        time_stages(exp, report, report / "timing_scratch")
        extract_split(exp, "test", features / "test", report, args.limit)
        import torch

        torch.cuda.empty_cache()
        print(f"extraction done after {time.time() - started:.0f}s", flush=True)
    analyse(features, report, args.limit, args.workers)
    print(f"finished after {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()

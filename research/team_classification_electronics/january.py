"""Run the January 2026 team-classification code, unchanged, from legacy/."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path("/home/kuba/projects/tactifoot_vision")
SPLITS = REPO / "data/soccernet/tracking/extracted"
CACHE = REPO / "results/team_classification/raw/classification"
SAM2_REPO = REPO / "external/segment-anything-2-real-time"
LEGACY = Path(__file__).parent / "legacy"


def _load(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_experiment() -> types.ModuleType:
    """Import the experiment script with the classifier module it was written against."""
    classifier = _load("january_classifier", LEGACY / "classifier.py")
    sys.modules["tactifoot_vision"] = types.ModuleType("tactifoot_vision")
    sys.modules["tactifoot_vision.team"] = classifier
    return _load("january_experiment", LEGACY / "run_team_classification_experiment.py")


def experiment_args(exp: types.ModuleType, out: Path, backends: str):
    """Arguments of the December 2025 configuration that produced the cache."""
    return exp.parse_args(
        [
            "--structured-results-root", str(out),
            "--output-csv", str(out / "metrics.csv"),
            "--sample-seconds", "0.2",
            "--player-class-ids=-1",
            "--mot-team-source", "gameinfo",
            "--embedding-backends", backends,
            "--resnet-batch-size", "16",
            "--cmeans-max-iter", "75",
            "--num-workers", "1",
        ]
    )


class Clip:
    """One sequence, read with the January loaders."""

    def __init__(self, exp: types.ModuleType, seq_dir: Path, args) -> None:
        self.exp = exp
        self.args = args
        self.dir = seq_dir
        self.meta = exp.read_sequence_metadata(seq_dir)
        self.gt = exp.load_ground_truth(seq_dir)
        self.class_col = exp.resolve_column_name(self.gt, args.class_column_name, args.class_column_index)
        self.team_col = exp.resolve_column_name(self.gt, args.team_column_name, args.team_column_index)
        self.teams = exp.parse_soccernet_gameinfo_team_map(seq_dir)
        self.frames = exp.compute_frame_indices(self.meta, args.sample_seconds, None)

    def center(self, ratios: list[float]):
        by_ratio = self.exp.extract_player_crops_center_multi_ratio(
            self.meta, self.gt, self.frames, self.class_col, self.team_col, [-1], {}, self.args, ratios,
            track_team_map=self.teams,
        )
        # The returned crops are views, so copy them before the frames are released.
        return {r: ([c.copy() for c in crops], y, info) for r, (crops, y, info) in by_ratio.items()}

    def masked(self, method: str, sam2_cropper=None):
        return self.exp.extract_player_crops(
            self.meta, self.gt, self.frames, self.class_col, self.team_col, [-1], {}, self.args, 1.0,
            crop_method=method, sam2_cropper=sam2_cropper, track_team_map=self.teams,
        )

    def save(self, data, ratio: float, method: str = "center") -> list[dict]:
        """Embed and store features exactly as the January grid did."""
        crops, labels, infos = data
        return self.exp.run_experiment_for_sequence(
            self.meta.name, crops, labels, infos, ["rgb"], [None], self.args, [], ratio, method, "umap_color"
        )


def usable(crop) -> bool:
    return crop is not None and crop.size > 0 and min(crop.shape[:2]) >= 4


def make_sam2(exp: types.ModuleType, *, audit: bool = True):
    """SAM2 cropper with pixel prompts normalized; optionally also replay the January prompts."""

    class CorrectedSam2Cropper(exp.Sam2Cropper):
        def _init_predictor(self):
            predictor = super()._init_predictor()
            predict = predictor.predict
            self.normalize = True
            self.inside: dict[bool, list[float]] = {True: [], False: []}
            self.measure = False
            self.boxes = None

            def patched(*args, **kwargs):
                kwargs["normalize_coords"] = self.normalize
                masks, scores, low = predict(*args, **kwargs)
                if self.measure:
                    stack = masks[:, 0] if masks.ndim == 4 else masks
                    for mask, (x1, y1, x2, y2) in zip(stack, self.boxes.astype(int)):
                        total = float(mask.sum())
                        if total:
                            self.inside[self.normalize].append(float(mask[y1:y2, x1:x2].sum()) / total)
                return masks, scores, low

            predictor.predict = patched
            return predictor

        def reset(self, keep_january_histograms: bool = False) -> None:
            self.inside = {True: [], False: []}
            self.frame_no = 0
            self.keep = keep_january_histograms
            self.january_hist: list[np.ndarray] = []
            self.failed = {"corrected": 0, "january": 0}
            self.january_kept = 0

        def extract_crops(self, frame, bboxes):
            self.boxes = bboxes
            if not audit:
                self.normalize = True
                return super().extract_crops(frame, bboxes)
            self.measure = self.frame_no % 10 == 0
            self.frame_no += 1

            self.normalize = False
            january = super().extract_crops(frame, bboxes)
            self.failed["january"] += sum(c is None for c in january)
            final = [
                frame[int(y1):int(y2), int(x1):int(x2)] if c is None else c
                for c, (x1, y1, x2, y2) in zip(january, bboxes)
            ]
            final = [c for c in final if usable(c)]
            self.january_kept += len(final)
            if self.keep and final:
                self.january_hist.append(exp.compute_color_hist_features(final, "rgb", 32, 1.0))

            self.normalize = True
            corrected = super().extract_crops(frame, bboxes)
            self.failed["corrected"] += sum(c is None for c in corrected)
            return corrected

    return CorrectedSam2Cropper(
        SAM2_REPO / "sam2/configs/sam2.1/sam2.1_hiera_s.yaml",
        SAM2_REPO / "checkpoints/sam2.1_hiera_small.pt",
        device="cuda",
    )

"""LaTeX bodies of the result tables of article_electronics.tex.

Run electronics_revision_analyses.py first. The output, cache/electronics_revision/tables.json,
holds one tabular body per table label; the bodies are pasted into the article unchanged.

    uv run --no-project --with numpy==2.1.1 --with pandas==2.3.3 python electronics_revision_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

CACHE = Path(__file__).resolve().parent / "cache" / "electronics_revision"
MATCHES = {"train": (4, 6, 9), "test": (7, 8, 11)}

RESULT_ROWS = [
    ("Features", [
        ("baseline", "CLIP + RGB (baseline)"),
        ("baseline_hue", "CLIP + hue"),
        ("clip_only", "CLIP only"),
        ("siglip_rgb", "SigLIP + RGB"),
        ("siglip_hue", "SigLIP + hue"),
        ("siglip_only", "SigLIP only"),
        ("resnet_rgb", "ResNet-18 + RGB"),
        ("resnet_hue", "ResNet-18 + hue"),
        ("resnet_only", "ResNet-18 only"),
        ("hist_rgb", "RGB histogram only"),
        ("hist_hue", "Hue histogram only"),
    ]),
    ("Standardized features", [
        ("std_baseline", "CLIP + RGB"),
        ("std_siglip_rgb", "SigLIP + RGB"),
        ("std_hist_rgb", "RGB histogram only"),
    ]),
    ("Preprocessing", [
        ("crop_1.0", "Full box"),
        ("grabcut", "GrabCut"),
        ("sam2", "SAM2"),
    ]),
    ("Reduction and clustering", [
        ("umap28", "UMAP, $d=28$"),
        ("cmeans_75", "Fuzzy c-means"),
        ("gmm", "GMM"),
        ("gae_kmeans", "GAE + k-means"),
        ("gae_gmm", "GAE + GMM"),
    ]),
]
TRACK_ROWS = [
    ("baseline", "CLIP + RGB"),
    ("siglip_rgb", "SigLIP + RGB"),
    ("resnet_rgb", "ResNet-18 + RGB"),
    ("hist_rgb", "RGB histogram"),
    ("std_hist_rgb", "Std. RGB histogram"),
]
PAIRS = {
    "D1": "CLIP + RGB vs. CLIP + hue",
    "D2": "RGB hist. vs. CLIP only",
    "D3": "SigLIP vs. CLIP",
    "D4": "SigLIP vs. RGB hist.",
    "D5": "SigLIP vs. std. RGB hist.",
    "D6": "Std. SigLIP vs. std. RGB hist.",
    "D7": "UMAP vs. no reduction",
    "D8": "Track mean vs. vote (CLIP)",
    "D9": "GAE + GMM vs. GMM",
    "D10": "$r=0.2$ vs. full box",
    "D11": "$r=0.2$ vs. SAM2",
    "D12": "SigLIP vs. std. RGB hist., track mean",
    "H1": "SigLIP vs. std. RGB hist.",
    "H2": "SigLIP vs. RGB hist.",
    "H3": "SigLIP vs. CLIP",
    "H4": "$r=0.2$ vs. full box",
    "H5": "$r=0.2$ vs. SAM2",
    "H6": "UMAP vs. no reduction",
    "H7": "GAE + GMM vs. GMM",
    "H8": "Track mean vs. vote (CLIP)",
    "H9": "SigLIP vs. std. RGB hist., track mean",
}
# Configurations frozen for the held-out matches; nothing else of that split is reported.
FROZEN = set(json.loads((CACHE / "frozen_configurations.json").read_text())["configurations"])


def row(cells: list[str]) -> str:
    return " & ".join(cells) + r" \\"


def count(value) -> str:
    return f"{int(value):,}".replace(",", "{,}")


def signed(value: float, digits: int = 1) -> str:
    text = f"{value:+.{digits}f}"
    if float(text) == 0:
        text = text[1:]
    return f"${text}$"


def p_value(value: float) -> str:
    return "$<$0.001" if value < 0.001 else f"{value:.3f}"


def flow() -> str:
    tables = {}
    for split in MATCHES:
        table = pd.read_csv(CACHE / f"sample_flow_{split}.csv")
        table["clips"] = 1
        table["excluded"] = table[["sampled_referee", "sampled_ball", "sampled_other"]].sum(axis=1)
        tables[split] = table.groupby("game").sum(numeric_only=True)
    fields = [
        ("clips", "Clips"),
        ("annotated_frames", "Annotated frames"),
        ("sampled_frames", "Sampled frames"),
        ("excluded", "Referee, ball, other boxes"),
        ("sampled_team", "Team boxes"),
        ("too_small_at_0.2", "Dropped, crop side $<4$ px"),
        ("crops_0.2", "Crops at $r=0.2$"),
        ("full_box_fallback_at_0.2", "\\quad using the full box"),
        ("goalkeeper_crops_0.2", "\\quad of goalkeepers"),
        ("tracks_0.2", "Tracks"),
    ]
    lines = []
    for field, label in fields:
        cells = [label]
        for split, games in MATCHES.items():
            values = tables[split][field]
            cells += [count(values[g]) for g in games] + [count(values.sum())]
        lines.append(row(cells))
    return "\n".join(lines)


def results() -> str:
    summary = pd.read_csv(CACHE / "summary.csv").set_index(["split", "config", "unit"])["mean"]
    match = pd.read_csv(CACHE / "per_match.csv").set_index(["split", "game", "config", "unit"])["mean"]
    columns = [(split, game) for split, games in MATCHES.items() for game in (*games, "All")]
    values = {}
    for _, configs in RESULT_ROWS:
        for config, _ in configs:
            for split, game in columns:
                if split == "test" and config not in FROZEN:
                    continue
                key = (split, config, "crop") if game == "All" else (split, game, config, "crop")
                values[(config, split, game)] = round((summary if game == "All" else match)[key], 3)
    best = {column: max(v for (_, *c), v in values.items() if tuple(c) == column) for column in columns}
    lines = []
    for group, configs in RESULT_ROWS:
        if lines:
            lines.append(r"\addlinespace[3pt]")
        lines.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{{group}}}}} \\")
        for config, label in configs:
            cells = []
            for split, game in columns:
                value = values.get((config, split, game))
                text = "" if value is None else f"{value:.3f}"
                cells.append(rf"\textbf{{{text}}}" if value is not None and value == best[(split, game)] else text)
            lines.append(row([rf"\quad {label}", *cells]))
    return "\n".join(lines)


def aggregation() -> str:
    summary = pd.read_csv(CACHE / "summary.csv").set_index(["split", "config", "unit"])["mean"]
    both = pd.concat([pd.read_csv(CACHE / "paired_tests.csv"), pd.read_csv(CACHE / "paired_descriptive.csv")], ignore_index=True)
    lines = []
    for split, title in (("train", "Development, 1{,}224 tracks"), ("test", "Held-out, 1{,}038 tracks")):
        if lines:
            lines.append(r"\addlinespace[3pt]")
        lines.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for config, label in TRACK_ROWS:
            scores = [round(summary[(split, config, unit)], 3) for unit in ("track_crop", "vote", "mean")]
            cells = [rf"\textbf{{{v:.3f}}}" if v == max(scores) else f"{v:.3f}" for v in scores]
            diff = both[
                both.split.eq(split) & both.a.eq(config) & both.a_unit.eq("mean") & both.b.eq(config) & both.b_unit.eq("vote")
            ].iloc[0]
            text = f"{signed(diff['diff'] * 100)} [{signed(diff.ci_low * 100)}, {signed(diff.ci_high * 100)}]"
            excludes_zero = diff.ci_low > 0 or diff.ci_high < 0
            cells.append(rf"\textbf{{\boldmath {text}}}" if excludes_zero else text)
            lines.append(row([rf"\quad {label}", *cells]))
    return "\n".join(lines)


def paired() -> str:
    tests = pd.read_csv(CACHE / "paired_tests.csv")
    lines = []
    for split, title in (("train", "Development"), ("test", "Held-out, frozen")):
        games = MATCHES[split]
        if lines:
            lines.append(r"\midrule")
        lines.append(row([rf"\textit{{{title}}}", *(rf"\textit{{{g}}}" for g in games), "", ""]))
        for _, test in tests[tests.split.eq(split)].iterrows():
            digits = 2 if test["id"] == "D1" else 1
            overall = (
                f"{signed(test['diff'] * 100, digits)} "
                f"[{signed(test.ci_low * 100, digits)}, {signed(test.ci_high * 100, digits)}]"
            )
            p = p_value(test.p_holm)
            if test.p_holm < 0.05:
                overall, p = rf"\textbf{{\boldmath {overall}}}", rf"\textbf{{\boldmath {p}}}"
            cells = [rf"\quad {PAIRS[test['id']]}", *(signed(test[f"diff_match_{g}"] * 100, digits) for g in games), overall, p]
            lines.append(row(cells))
    return "\n".join(lines)


def timing() -> str:
    seconds = pd.read_csv(CACHE / "timing.csv").pivot(index="clip", columns="stage", values="seconds")
    shared = seconds.centre_crop_with_decoding + seconds.rgb_histogram
    lines = [
        ("RGB histogram", shared + seconds.kmeans_histogram),
        ("Standardized RGB histogram", shared + seconds.standardised_histogram_kmeans),
        ("ResNet-18 + RGB", shared + seconds.resnet18_embedding + seconds.kmeans_resnet18_rgb),
        ("CLIP + RGB", shared + seconds.clip_embedding + seconds.kmeans_clip_rgb),
        ("SigLIP + RGB", shared + seconds.siglip_embedding + seconds.kmeans_siglip_rgb),
        (None, None),
        ("Center crop", seconds.centre_crop_with_decoding),
        ("GrabCut", seconds.grabcut_with_decoding),
        ("SAM2", seconds.sam2_with_decoding),
        ("UMAP, $d=28$", seconds.umap28),
        ("GAE training", seconds.gae_training),
        ("GMM", seconds.gmm),
    ]
    out = [r"\multicolumn{2}{@{}l}{\textbf{Complete pipelines}} \\"]
    for label, value in lines:
        if label is None:
            out += [r"\addlinespace", r"\multicolumn{2}{@{}l}{\textbf{Single stages}} \\"]
        else:
            out.append(row([label, f"{value.median():.1f}" if value.median() >= 10 else f"{value.median():.2f}"]))
    return "\n".join(out)


def main() -> None:
    tables = {"flow": flow(), "main_results": results(), "aggregation": aggregation(), "paired": paired(), "timing": timing()}
    (CACHE / "tables.json").write_text(json.dumps(tables, indent=1) + "\n")
    for label, body in tables.items():
        print(f"\n## tab:{label}\n{body}")


if __name__ == "__main__":
    main()

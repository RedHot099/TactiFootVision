"""Per-clip scores for the Electronics revision. Statistics are computed from its CSV outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

DIMS = tuple(range(3, 54, 5))
SEEDS = tuple(range(5))
WEIGHTS = (0.1, 0.5, 1.0, 2.0, 5.0)
HIST = 96


def kmeans(x, seed: int = 0):
    return KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(x)


def gmm(x, seed: int = 0):
    model = GaussianMixture(n_components=2, covariance_type="diag", n_init=5, random_state=seed, reg_covar=1e-6)
    return model.fit_predict(x)


def l2(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def zscore(x):
    return StandardScaler().fit_transform(x)


def standard_block(x):
    return zscore(np.concatenate([l2(x[:, :-HIST]), x[:, -HIST:]], axis=1))


def swap_accuracy(truth, pred, weight=None) -> float:
    score = float(np.average(truth == pred, weights=weight))
    return max(score, 1.0 - score)


def cluster_accuracy(x, y) -> float:
    return swap_accuracy(y, kmeans(x))


def umap_fit(x, dim: int, seed: int = 0):
    import umap

    return umap.UMAP(
        n_components=dim, n_neighbors=15, min_dist=0.1, metric="euclidean", random_state=seed
    ).fit_transform(x)


def warm_up() -> None:
    x = np.random.default_rng(0).normal(size=(120, 96)).astype(np.float32)
    umap_fit(x, 3)
    kmeans(x)


def knn_graph(x, k: int = 20):
    """Normalized symmetric kNN adjacency of the published GAE."""
    n = len(x)
    index = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(x).kneighbors(x, return_distance=False)
    src = np.repeat(np.arange(n), k)
    dst = index[:, 1:].reshape(-1)
    a, b = np.concatenate([src, dst]), np.concatenate([dst, src])
    keep = a != b
    key = np.unique(a[keep].astype(np.int64) * n + b[keep])
    src, dst = key // n, key % n
    a, b = np.concatenate([src, np.arange(n)]), np.concatenate([dst, np.arange(n)])
    degree = np.zeros(n, dtype=np.float32)
    np.add.at(degree, a, 1.0)
    scale = 1.0 / np.sqrt(degree + 1e-12)
    adjacency = torch.sparse_coo_tensor(
        torch.tensor(np.vstack([a, b]), dtype=torch.int64),
        torch.tensor(scale[a] * scale[b], dtype=torch.float32),
        (n, n),
    ).coalesce()
    return adjacency, src, dst


def gae(x, seed: int = 0, graph=None):
    """Published GAE, with the seed set before the weights are initialized."""
    x = l2(np.asarray(x, dtype=np.float32))
    adjacency, src, dst = graph or knn_graph(x)
    features = torch.tensor(x)
    torch.manual_seed(seed)
    first = torch.nn.Linear(x.shape[1], 64, bias=False)
    second = torch.nn.Linear(64, 32, bias=False)
    optimiser = torch.optim.Adam([*first.parameters(), *second.parameters()], lr=5e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    pos_a, pos_b = torch.tensor(src), torch.tensor(dst)

    def encode():
        hidden = torch.relu(first(torch.sparse.mm(adjacency, features)))
        return second(torch.sparse.mm(adjacency, hidden))

    for _ in range(30):
        z = encode()
        neg_a = torch.tensor(rng.integers(0, len(x), size=len(src)))
        neg_b = torch.tensor(rng.integers(0, len(x), size=len(src)))
        loss = (
            torch.nn.functional.softplus(-(z[pos_a] * z[pos_b]).sum(1)).mean()
            + torch.nn.functional.softplus((z[neg_a] * z[neg_b]).sum(1)).mean()
        )
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        return encode().numpy()


def load(path: Path) -> dict:
    with np.load(path) as data:
        return {
            "x": data["features"].astype(np.float32),
            "y": data["labels"].astype(int),
            "frame": data["frame_index"].astype(int),
            "track": data["player_id"].astype(int),
        }


def unit_scores(data: dict, pred, pooled=None) -> dict[str, dict]:
    """Accuracy at the four units defined in frozen_configurations.json."""
    y, track, frame = data["y"], data["track"], data["frame"]
    tracks, inverse, size = np.unique(track, return_inverse=True, return_counts=True)
    ones = np.bincount(inverse, weights=pred, minlength=len(tracks))
    order = np.lexsort((frame, inverse))
    earliest = order[np.r_[0, np.cumsum(size)[:-1]]]
    tie = 2 * ones == size
    vote = np.where(tie, pred[earliest], (2 * ones > size).astype(int))
    truth = y[earliest]
    out = {
        "crop": {"accuracy": swap_accuracy(y, pred), "n": len(y)},
        "track_crop": {"accuracy": swap_accuracy(y, pred, 1.0 / size[inverse]), "n": len(tracks)},
        "vote": {"accuracy": swap_accuracy(truth, vote), "n": len(tracks), "ties": int(tie.sum())},
    }
    if pooled is not None:
        total = np.zeros((len(tracks), pooled.shape[1]), dtype=np.float64)
        np.add.at(total, inverse, pooled)
        mean = (total / size[:, None]).astype(np.float32)
        out["mean"] = {"accuracy": swap_accuracy(truth, kmeans(mean)), "n": len(tracks)}
    return out


def january_cmeans(x, max_iter: int):
    """Fuzzy c-means of the January script (m=2, tolerance 1e-4, seed 0)."""
    return january_memberships(x, max_iter).argmax(0)


def january_memberships(x, max_iter: int):
    """Memberships (2 x crops) of january_cmeans."""
    data = np.asarray(x, dtype=float)
    u = np.random.default_rng(0).random((2, len(data)))
    u /= u.sum(0, keepdims=True)
    for _ in range(max_iter):
        previous = u.copy()
        um = u**2.0
        centres = (um @ data) / np.clip(um.sum(1, keepdims=True), 1e-8, None)
        distance = np.linalg.norm(data[None] - centres[:, None], axis=2) + 1e-8
        inverse = distance**-2.0
        u = inverse / inverse.sum(0, keepdims=True)
        if np.linalg.norm(u - previous) < 1e-4:
            break
    return u


def common_crops(a: dict, b: dict):
    key_a = a["frame"] * 100000 + a["track"]
    key_b = b["frame"] * 100000 + b["track"]
    _, ia, ib = np.intersect1d(key_a, key_b, return_indices=True)
    ia_sorted = np.argsort(ia)
    return ia[ia_sorted], ib[ia_sorted]


def analyse_clip(job: tuple[str, str, int, str, str]) -> list[dict]:
    split, clip, game, fresh_root, cache_root = job
    torch.set_num_threads(1)
    fresh, cache, name = Path(fresh_root), Path(cache_root), clip.lower()
    train = split == "train"
    root = cache if train else fresh
    rows: list[dict] = []

    def add(config: str, data: dict, pred, pooled=None, seed: int = 0, units: tuple[str, ...] | None = None):
        for unit, score in unit_scores(data, np.asarray(pred).astype(int), pooled).items():
            if units is None or unit in units:
                rows.append(
                    {"split": split, "game": game, "clip": clip, "config": config, "unit": unit, "seed": seed, **score}
                )

    def plain(config: str, data: dict, x, seeds=(0,)):
        for seed in seeds:
            add(config, data, kmeans(x, seed), x if seed == 0 else None, seed, None if seed == 0 else ("crop",))

    base = {b: load(root / f"rgb/crop_0.2/{b}/{name}.npz") for b in ("clip", "siglip", "resnet16")}
    c, s, r = base["clip"], base["siglip"], base["resnet16"]
    hist = c["x"][:, -HIST:]
    plain("baseline", c, c["x"], SEEDS)
    plain("siglip_rgb", s, s["x"], SEEDS)
    plain("resnet_rgb", r, r["x"], SEEDS)
    plain("hist_rgb", c, hist, SEEDS)
    plain("std_hist_rgb", c, zscore(hist), SEEDS)
    plain("std_baseline", c, standard_block(c["x"]))
    plain("std_siglip_rgb", s, standard_block(s["x"]), SEEDS)

    sam2 = load(fresh / f"rgb/sam2_mask/clip/{name}.npz")
    plain("sam2", sam2, sam2["x"])
    full = load(root / f"rgb/crop_1.0/clip/{name}.npz")
    plain("crop_1.0", full, full["x"])
    pairs = {"crop_1.0": full, "sam2": sam2}

    if train:
        plain("clip_only", c, c["x"][:, :-HIST])
        plain("siglip_only", s, s["x"][:, :-HIST])
        hue = load(cache / f"h/crop_0.2/clip/{name}.npz")
        plain("baseline_hue", hue, hue["x"])
        plain("hist_hue", hue, hue["x"][:, -32:])
        for ratio in ("0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"):
            data = load((fresh if ratio == "0.9" else cache) / f"rgb/crop_{ratio}/clip/{name}.npz")
            plain(f"crop_{ratio}", data, data["x"])
        pairs["grabcut"] = load(cache / f"rgb/opencv_mask/clip/{name}.npz")
        plain("grabcut", pairs["grabcut"], pairs["grabcut"]["x"])
        january = load(cache / f"rgb/sam2_mask/clip/{name}.npz")
        plain("sam2_january", january, january["x"])
        new = load(fresh / f"rgb/crop_0.2/clip/{name}.npz")
        plain("baseline_reextracted", new, new["x"])
        for iterations in (50, 75):
            add(f"cmeans_{iterations}", c, january_cmeans(c["x"], iterations), units=("crop",))
        embedding = l2(c["x"][:, :-HIST])
        for weight in WEIGHTS:
            before = zscore(np.concatenate([embedding, weight * hist], axis=1))
            after = zscore(np.concatenate([embedding, hist], axis=1))
            after[:, -HIST:] *= weight
            add(f"weight_before_z_{weight}", c, kmeans(before), units=("crop",))
            add(f"weight_after_z_{weight}", c, kmeans(after), units=("crop",))
        for dim in (28, 53):
            cached = np.load(cache / f"rgb/crop_0.2/clip/umap_{dim}/{name}.npy")
            add(f"january_umap{dim}", c, kmeans(cached), units=("crop",))

    for other, data in pairs.items():
        ia, ib = common_crops(c, data)
        for label, part, index in ((f"common_{other}_baseline", c, ia), (f"common_{other}", data, ib)):
            subset = {k: v[index] for k, v in part.items()}
            add(label, subset, kmeans(subset["x"]), units=("crop",))

    unit_input = l2(c["x"])
    scaled = zscore(unit_input)
    add("gmm", c, gmm(scaled))
    add("kmeans_same_input", c, kmeans(scaled), units=("crop",))
    graph = knn_graph(unit_input)
    smooth = torch.sparse.mm(graph[0], torch.sparse.mm(graph[0], torch.tensor(unit_input))).numpy()
    smooth = zscore(smooth)
    add("graph_smoothing_gmm", c, gmm(smooth), units=("crop",))
    for seed in SEEDS:
        z = zscore(gae(c["x"], seed, graph))
        add("gae_gmm", c, gmm(z, seed), seed=seed, units=None if seed == 0 else ("crop",))
        if seed == 0:
            add("gae_kmeans", c, kmeans(z), units=("crop",))
        else:
            add("gmm", c, gmm(scaled, seed), seed=seed, units=("crop",))

    for seed in SEEDS:
        reduced = umap_fit(c["x"], 28, seed)
        if seed == 0:
            add("umap28", c, kmeans(reduced), reduced)
            if train:
                add("umap28_gae_gmm", c, gmm(zscore(gae(reduced))), units=("crop",))
        else:
            add("umap28", c, kmeans(reduced, 0), seed=seed, units=("crop",))
    if train:
        for dim in DIMS:
            if dim != 28:
                add(f"umap{dim}", c, kmeans(umap_fit(c["x"], dim)), units=("crop",))
    return rows

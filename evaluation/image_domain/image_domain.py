"""Image-domain analysis: paired KID and DINOv2 self-organizing maps (Sections 3.6.1, 4.2 and 4.3, Table S1).

Uses the cached image features in features/ (written by extract_features.py from the images in data/)
and writes to this folder:

  kid_subsets.csv          case identifiers of the 50 paired subsets (development: 50 of 100 cases;
                           held-out: 16 of 40 cases), drawn with numpy.random.RandomState(42)
  kid_results.csv          KID mean and SD (ddof = 0) over the 50 subsets, InceptionV3 and DINOv2
  kid_per_subset.csv       KID of every subset
  kid_ordering.csv         subsets in which KID(Full) < KID(Simplified) < KID(Plain SD)
  som_main_K5.json         SOM trained on D2, Full D3 projected; K = 5 clusters, transition matrix,
                           node occupancy, retention
  som_main_K3_7.csv        K = 3-7 sensitivity: retention, chance agreement, Cohen's kappa (95% CI,
                           2,000 case resamples with numpy.random.default_rng(42))
  som_simplified_K5.json   SOM trained on Full D3, Simplified D3 projected; K = 5
  case_assignments.csv     best-matching units and clusters of every case

KID: clean-fid kernel_distance (cubic polynomial kernel, unbiased MMD^2) on the cases of each subset,
reference and generated images of the same cases; values in raw units (x 10^3 in the manuscript).
SOM: MiniSom 2.3.5, 10 x 10 grid, sigma 1.5, learning rate 0.5, Gaussian neighbourhood, PCA
initialization, 20,000 random-order iterations, random_seed 42; K-means on the node weights
(random_state 42, n_init 10).

Usage:  python image_domain.py
Requires numpy, scikit-learn, clean-fid and minisom==2.3.5.
"""

import csv
import json
from pathlib import Path

import numpy as np
from cleanfid import fid
from minisom import MiniSom
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent
FEATURES = HERE / "features"
SEED = 42
N_BOOT = 2000
BACKBONES = ("InceptionV3", "DINOv2")
CONDITIONS = (("Full", "Full", "D2", "development"), ("Simplified", "Simplified", "D2", "development"),
              ("Plain SD", "PlainSD", "D2", "development"), ("Held-out", "Heldout", "D2ext", "held-out"))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def features(backbone, group):
    return np.load(FEATURES / f"{backbone}_{group}.npy", allow_pickle=False).astype(np.float64)


def case_order():
    with (FEATURES / "index.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    order = {}
    for row in rows:
        order.setdefault(row["group"], []).append(row["case_id"])
    assert order["D2"] == order["Full"] == order["Simplified"] == order["PlainSD"]
    assert order["D2ext"] == order["Heldout"]
    return {"development": order["D2"], "held-out": order["D2ext"]}


def draws(n, size):
    state = np.random.RandomState(SEED)
    return np.array([np.sort(state.choice(n, size, replace=False)) for _ in range(50)])


def run_kid(cases):
    subsets = {"development": draws(100, 50), "held-out": draws(40, 16)}
    write_csv(HERE / "kid_subsets.csv", [dict(set=name, subset=i, case_ids=" ".join(cases[name][j] for j in idx))
                                        for name, array in subsets.items() for i, idx in enumerate(array, 1)])
    results, per_subset, ordering = [], [], []
    for backbone in BACKBONES:
        by_condition = {}
        for condition, generated, reference, group in CONDITIONS:
            x, y = features(backbone, reference), features(backbone, generated)
            scores = np.array([fid.kernel_distance(x[idx], y[idx], num_subsets=1) for idx in subsets[group]])
            by_condition[condition] = scores
            results.append(dict(condition=condition, backbone=backbone, ref=reference, gen=generated, n_cases=len(x),
                                subset_size=subsets[group].shape[1], n_subsets=len(scores),
                                kid_mean=float(scores.mean()), kid_sd=float(scores.std(ddof=0))))
            per_subset.extend(dict(condition=condition, backbone=backbone, subset_index=i, kid=float(s))
                              for i, s in enumerate(scores, 1))
        full, simple, plain = (by_condition[k] for k in ("Full", "Simplified", "Plain SD"))
        ordered = (full < simple) & (simple < plain)
        ordering.append(dict(backbone=backbone, n_subsets=len(full), ordered_subsets=int(ordered.sum()),
                             full_lt_simplified=int((full < simple).sum()),
                             simplified_lt_plain_sd=int((simple < plain).sum()),
                             violating_subset_indices="|".join(map(str, np.flatnonzero(~ordered) + 1))))
    write_csv(HERE / "kid_results.csv", results)
    write_csv(HERE / "kid_per_subset.csv", per_subset)
    write_csv(HERE / "kid_ordering.csv", ordering)


def retention(base, projected, k):
    matrix = np.zeros((k, k), int)
    np.add.at(matrix, (base - 1, projected - 1), 1)
    n, row, col = matrix.sum(), matrix.sum(1), matrix.sum(0)
    per_cluster = np.divide(np.diag(matrix), row, out=np.zeros(k), where=row > 0)
    observed, chance = np.trace(matrix) / n, (row * col).sum() / n ** 2
    return dict(tm=matrix, row=row, col=col, retained=int(np.trace(matrix)), overall=observed,
                macro=per_cluster.mean(), macro_nonempty=per_cluster[row > 0].mean(), per_cluster=per_cluster,
                chance=chance, kappa=(observed - chance) / (1 - chance) if chance < 1 else 0.0)


def kappa_interval(base, projected, k):
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(base), len(base))
        values.append(retention(base[i], projected[i], k)["kappa"])
    return np.percentile(values, (2.5, 97.5))


def train(data):
    som = MiniSom(10, 10, data.shape[1], sigma=1.5, learning_rate=0.5, random_seed=SEED,
                  neighborhood_function="gaussian", activation_distance="euclidean", topology="rectangular")
    som.pca_weights_init(data)
    som.train_random(data, num_iteration=20000)
    return som


def bmus(som, data):
    return np.array([som.winner(f) for f in data])


def node_clusters(som, k):
    weights = som.get_weights()
    return KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(weights.reshape(-1, weights.shape[-1])).reshape(10, 10)


def occupancy(bmu):
    counts = np.zeros((10, 10), int)
    np.add.at(counts, (bmu[:, 0], bmu[:, 1]), 1)
    return counts


def summary(m, nodes, base_bmu, projected_bmu):
    base, projected = occupancy(base_bmu), occupancy(projected_bmu)
    return dict(K=len(m["row"]), n_cases=int(m["tm"].sum()), cluster_id=list(range(1, len(m["row"]) + 1)),
                base_cluster_counts=m["row"].tolist(), projected_cluster_counts=m["col"].tolist(),
                transition_matrix=m["tm"].tolist(), retained=m["retained"], overall_retention=float(m["overall"]),
                macro_retention=float(m["macro"]), macro_retention_nonempty=float(m["macro_nonempty"]),
                per_base_cluster_retention=m["per_cluster"].tolist(), som_node_clusters=(nodes + 1).tolist(),
                base_node_occupancy=base.tolist(), projected_node_occupancy=projected.tolist(),
                node_occupancy_diff=(projected - base).tolist())


def run_som(cases):
    d2, full, simplified = (features("DINOv2", g) for g in ("D2", "Full", "Simplified"))
    main = train(d2)
    main_bmu = [bmus(main, v) for v in (d2, full, simplified)]
    assignments, sensitivity = {}, []
    for k in range(3, 8):
        nodes = node_clusters(main, k)
        labels = [nodes[b[:, 0], b[:, 1]] + 1 for b in main_bmu]
        assignments[k] = labels
        m = retention(labels[0], labels[1], k)
        low, high = kappa_interval(labels[0], labels[1], k)
        top = int(np.argmax(m["col"]))
        sensitivity.append(dict(K=k, overall_retention=float(m["overall"]), macro_retention=float(m["macro"]),
                                chance_expected=float(m["chance"]), kappa=float(m["kappa"]), kappa_ci_low=float(low),
                                kappa_ci_high=float(high), largest_D3_cluster=int(m["col"][top]),
                                increase=int(m["col"][top] - m["row"][top])))
        if k == 5:
            result = summary(m, nodes, main_bmu[0], main_bmu[1])
            result.update(training_set="D2", projected_set="Full D3", D2_cluster_counts=result["base_cluster_counts"],
                          D3_cluster_counts=result["projected_cluster_counts"])
            (HERE / "som_main_K5.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_csv(HERE / "som_main_K3_7.csv", sensitivity)

    ablation = train(full)
    ablation_bmu = [bmus(ablation, v) for v in (full, simplified)]
    nodes = node_clusters(ablation, 5)
    ablation_labels = [nodes[b[:, 0], b[:, 1]] + 1 for b in ablation_bmu]
    m = retention(*ablation_labels, 5)
    result = summary(m, nodes, *ablation_bmu)
    top = int(np.argmax(m["col"]))
    result.update(training_set="Full D3", projected_set="Simplified D3", dominant_projected_cluster=top + 1,
                  full_count_in_dominant_projected_cluster=int(m["row"][top]),
                  simplified_count_in_dominant_projected_cluster=int(m["col"][top]),
                  increase=int(m["col"][top] - m["row"][top]), dominant_full_cluster=int(np.argmax(m["row"])) + 1,
                  dominant_full_cluster_count=int(np.max(m["row"])))
    (HERE / "som_simplified_K5.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    rows = []
    for i, case in enumerate(cases["development"]):
        row = dict(case_id=case)
        for name, bmu in zip(("D2", "D3", "Simplified"), main_bmu):
            row.update({f"{name}_main_BMU_x": int(bmu[i, 0]), f"{name}_main_BMU_y": int(bmu[i, 1])})
        for k, labels in assignments.items():
            row.update({f"{g}_main_K{k}": int(v[i]) for g, v in zip(("D2", "D3", "Simplified"), labels)})
        for name, bmu, labels in zip(("D3", "Simplified"), ablation_bmu, ablation_labels):
            row.update({f"{name}_ablation_BMU_x": int(bmu[i, 0]), f"{name}_ablation_BMU_y": int(bmu[i, 1]),
                        f"{name}_ablation_K5": int(labels[i])})
        rows.append(row)
    write_csv(HERE / "case_assignments.csv", rows)


if __name__ == "__main__":
    order = case_order()
    run_kid(order)
    run_som(order)
    print("Image-domain tables written to", HERE)

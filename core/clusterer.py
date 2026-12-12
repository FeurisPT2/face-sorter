import logging

import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.neighbors import NearestNeighbors

logger = logging.getLogger(__name__)

# ArcFace (512-D, L2-normalized): cosine distance = 1 - dot(u, v)
# Same person: often < 0.35–0.42; different people: typically > 0.50
DEFAULT_EPS = 0.42
MIN_EPS = 0.26
MAX_EPS = 0.58
SUSPICIOUS_SIM_FLOOR = 0.52
DEFAULT_METHOD = "agglomerative"
LARGE_N_AGGLOMERATIVE_LIMIT = 4000
SPARSE_CW_THRESHOLD = 2000
AUTO_TUNE_MAX_SAMPLE = 3000

MODEL_CLUSTERING_PROFILES = {
    "arcface_r50": {
        "default_eps": 0.42,
        "min_eps": 0.26,
        "max_eps": 0.58,
        "suspicious_floor": 0.52,
        "suggest_min": 0.46,
        "suggest_max": 0.72,
    },
    "glintr100": {
        "default_eps": 0.44,
        "min_eps": 0.28,
        "max_eps": 0.60,
        "suspicious_floor": 0.50,
        "suggest_min": 0.44,
        "suggest_max": 0.72,
    },
    "arcface_r100": {
        "default_eps": 0.44,
        "min_eps": 0.28,
        "max_eps": 0.60,
        "suspicious_floor": 0.50,
        "suggest_min": 0.44,
        "suggest_max": 0.72,
    },
    "sface": {
        "default_eps": 0.58,
        "min_eps": 0.40,
        "max_eps": 0.76,
        "suspicious_floor": 0.36,
        "suggest_min": 0.30,
        "suggest_max": 0.60,
    },
}


class FaceClusterer:
    @staticmethod
    def get_model_profile(recognition_model: str = "arcface_r50") -> dict:
        return dict(
            MODEL_CLUSTERING_PROFILES.get(
                recognition_model, MODEL_CLUSTERING_PROFILES["arcface_r50"]
            )
        )

    @staticmethod
    def _prepare_embeddings(faces_metadata):
        embeddings = [face["embedding"] for face in faces_metadata]
        X = np.array(embeddings, dtype=np.float32)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        return X / norms

    @staticmethod
    def _cluster_means(X, labels):
        cluster_means = {}
        for label in set(labels):
            if label == -1:
                continue
            idxs = np.where(labels == label)[0]
            mean_emb = np.mean(X[idxs], axis=0)
            norm = np.linalg.norm(mean_emb)
            if norm > 0:
                mean_emb = mean_emb / norm
            cluster_means[int(label)] = mean_emb
        return cluster_means

    @staticmethod
    def _suspicious_threshold(cluster_sims, floor: float = SUSPICIOUS_SIM_FLOOR):
        """Per-cluster adaptive threshold from cohesion of embeddings."""
        if len(cluster_sims) == 0:
            return floor
        median_sim = float(np.median(cluster_sims))
        return max(floor, median_sim - 0.14)

    @staticmethod
    def _normalize_labels(raw_labels, min_samples: int = 2) -> np.ndarray:
        """Map clusters smaller than min_samples to -1 and re-index remaining labels 0..K-1."""
        counts = {}
        for lbl in raw_labels:
            ilbl = int(lbl)
            if ilbl == -1:
                continue
            counts[ilbl] = counts.get(ilbl, 0) + 1

        remap = {}
        next_id = 0
        out = np.full(len(raw_labels), -1, dtype=int)
        for idx, lbl in enumerate(raw_labels):
            ilbl = int(lbl)
            if ilbl == -1 or counts.get(ilbl, 0) < min_samples:
                continue
            if ilbl not in remap:
                remap[ilbl] = next_id
                next_id += 1
            out[idx] = remap[ilbl]
        return out

    @staticmethod
    def _fit_dbscan(X, eps, min_samples=2, metric="cosine"):
        db = DBSCAN(eps=eps, min_samples=min_samples, metric=metric)
        return db.fit_predict(X)

    @staticmethod
    def _fit_chinese_whispers(
        X,
        eps: float,
        min_samples: int = 2,
        max_iter: int = 25,
        top_k: int = 64,
        sparse_threshold: int = SPARSE_CW_THRESHOLD,
    ) -> np.ndarray:
        n = len(X)
        if n < 2:
            return np.full(n, -1, dtype=int)

        X32 = np.asarray(X, dtype=np.float32)
        sim_thresh = float(1.0 - float(eps))
        labels = np.arange(n, dtype=int)
        rng = np.random.default_rng(42)

        if n <= sparse_threshold:
            S = np.clip(X32 @ X32.T, -1.0, 1.0)
            np.fill_diagonal(S, -1.0)
            W = np.where(S >= sim_thresh, np.maximum(S, 0.0) ** 2, 0.0)

            for _ in range(max_iter):
                changed = False
                order = rng.permutation(n)
                for idx in order:
                    row = W[idx]
                    nbrs = np.where(row > 0)[0]
                    if nbrs.size == 0:
                        continue
                    weight_by_label = {}
                    for nb in nbrs:
                        lbl = int(labels[nb])
                        weight_by_label[lbl] = weight_by_label.get(lbl, 0.0) + float(row[nb])
                    best_lbl = min(
                        weight_by_label.keys(),
                        key=lambda k: (-weight_by_label[k], k),
                    )
                    if labels[idx] != best_lbl:
                        labels[idx] = best_lbl
                        changed = True
                if not changed:
                    break

            return FaceClusterer._normalize_labels(labels, min_samples=min_samples)

        # Memory-bounded sparse k-NN graph construction in chunks
        adj_indices = [None] * n
        adj_weights = [None] * n
        chunk_size = 1024
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            sims = np.clip(X32[start:end] @ X32.T, -1.0, 1.0)
            for local_i in range(end - start):
                global_i = start + local_i
                row = sims[local_i]
                row[global_i] = -1.0
                nbrs = np.where(row >= sim_thresh)[0]
                if nbrs.size == 0:
                    adj_indices[global_i] = np.empty(0, dtype=np.int32)
                    adj_weights[global_i] = np.empty(0, dtype=np.float32)
                    continue
                if nbrs.size > top_k:
                    top_sel = np.argpartition(row[nbrs], -top_k)[-top_k:]
                    nbrs = np.sort(nbrs[top_sel])
                weights = (np.maximum(row[nbrs], 0.0) ** 2).astype(np.float32)
                adj_indices[global_i] = nbrs.astype(np.int32)
                adj_weights[global_i] = weights

        for _ in range(max_iter):
            changed = False
            order = rng.permutation(n)
            for idx in order:
                nbrs = adj_indices[idx]
                if nbrs.size == 0:
                    continue
                weights = adj_weights[idx]
                weight_by_label = {}
                for nb, w in zip(nbrs, weights):
                    lbl = int(labels[nb])
                    weight_by_label[lbl] = weight_by_label.get(lbl, 0.0) + float(w)
                best_lbl = min(
                    weight_by_label.keys(),
                    key=lambda k: (-weight_by_label[k], k),
                )
                if labels[idx] != best_lbl:
                    labels[idx] = best_lbl
                    changed = True
            if not changed:
                break

        return FaceClusterer._normalize_labels(labels, min_samples=min_samples)

    @staticmethod
    def _fit_clusters(
        X,
        eps: float,
        min_samples: int = 2,
        metric: str = "cosine",
        method: str = DEFAULT_METHOD,
    ) -> np.ndarray:
        n = len(X)
        if n == 0:
            return np.array([], dtype=int)

        if method == "dbscan":
            return FaceClusterer._fit_dbscan(X, eps, min_samples=min_samples, metric=metric)

        if method == "chinese_whispers":
            return FaceClusterer._fit_chinese_whispers(X, eps, min_samples=min_samples)

        # Default: Agglomerative Clustering with average cosine linkage (prevents chaining)
        if n < 2:
            return np.full(n, -1, dtype=int)

        if n > LARGE_N_AGGLOMERATIVE_LIMIT:
            logger.info(
                "Large dataset (%d faces > %d); switching agglomerative to OOM-safe sparse Chinese Whispers.",
                n,
                LARGE_N_AGGLOMERATIVE_LIMIT,
            )
            return FaceClusterer._fit_chinese_whispers(X, eps, min_samples=min_samples)

        agg = AgglomerativeClustering(
            n_clusters=None,
            metric=metric,
            linkage="average",
            distance_threshold=float(eps),
        )
        raw_labels = agg.fit_predict(X)
        return FaceClusterer._normalize_labels(raw_labels, min_samples=min_samples)

    @staticmethod
    def _knee_eps_from_kdist(k_distances):
        """Estimate clustering eps near the knee of sorted k-NN distances."""
        sorted_d = np.sort(k_distances)
        n = len(sorted_d)
        if n < 3:
            return float(np.median(sorted_d))

        x = np.linspace(0.0, 1.0, n)
        y = (sorted_d - sorted_d[0]) / (sorted_d[-1] - sorted_d[0] + 1e-9)
        line = x
        # Sorted k-NN curve is convex (lies below the diagonal y = x)
        dist_to_line = line - y
        knee_idx = int(np.argmax(dist_to_line))
        return float(sorted_d[knee_idx])

    @staticmethod
    def _estimate_eps_candidates(
        X,
        min_samples=2,
        min_eps=MIN_EPS,
        max_eps=MAX_EPS,
        default_eps=DEFAULT_EPS,
    ):
        """
        Build eps candidates from k-NN distance distribution (data-driven),
        then merge with a coarse grid scaled to the active recognition model.
        """
        n = len(X)
        if n < 2:
            return [default_eps]

        k = min(min_samples, n - 1)
        nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine")
        nn.fit(X)
        distances, _ = nn.kneighbors(X)
        k_dists = distances[:, k]

        knee_eps = FaceClusterer._knee_eps_from_kdist(k_dists)
        median_eps = float(np.median(k_dists))
        p45 = float(np.percentile(k_dists, 45))
        p55 = float(np.percentile(k_dists, 55))
        p65 = float(np.percentile(k_dists, 65))

        seeds = [knee_eps, median_eps, p45, p55, p65]
        candidates = set()
        for seed in seeds:
            for mult in (0.88, 0.94, 1.0, 1.06, 1.12):
                candidates.add(round(seed * mult, 3))

        grid_low = max(min_eps, default_eps - 0.12)
        grid_high = min(max_eps, default_eps + 0.12)
        for base in np.linspace(grid_low, grid_high, 9):
            candidates.add(round(float(base), 3))

        bounded = sorted({c for c in candidates if min_eps <= c <= max_eps})
        if not bounded:
            bounded = [
                round(float(v), 3)
                for v in np.linspace(min_eps + 0.04, max_eps - 0.04, 5)
            ]
        return bounded

    @staticmethod
    def _refine_eps_candidates(best_eps, min_eps=MIN_EPS, max_eps=MAX_EPS):
        fine = set()
        for delta in (-0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04):
            val = round(best_eps + delta, 3)
            if min_eps <= val <= max_eps:
                fine.add(val)
        return sorted(fine)

    @staticmethod
    def _score_clustering(
        X,
        labels,
        min_samples=2,
        suspicious_floor=SUSPICIOUS_SIM_FLOOR,
    ):
        """
        Face Clustering Quality Score v2 for face embeddings.
        Higher is better. Returns (score, debug_dict).
        """
        n = len(labels)
        if n == 0:
            return -1.0, {}

        noise_count = int(np.sum(labels == -1))
        noise_ratio = noise_count / n

        cluster_means = FaceClusterer._cluster_means(X, labels)
        cohesion_weighted = 0.0
        clustered_faces = 0
        suspicious_count = 0
        weak_clusters = 0
        total_multi_clusters = 0
        weak_sim_cutoff = min(0.50, suspicious_floor - 0.02)

        for label, mean_emb in cluster_means.items():
            idxs = np.where(labels == label)[0]
            size = len(idxs)
            if size < min_samples:
                continue

            total_multi_clusters += 1
            embs = X[idxs]
            sims = embs @ mean_emb
            clustered_faces += size

            cohesion_weighted += float(np.sum(sims))
            susp_th = FaceClusterer._suspicious_threshold(sims, floor=suspicious_floor)
            suspicious_count += int(np.sum(sims < susp_th))

            if float(np.min(sims)) < weak_sim_cutoff:
                weak_clusters += 1

        if clustered_faces == 0:
            return -1.0, {"noise_ratio": noise_ratio}

        f_coverage = clustered_faces / n
        f_cohesion = cohesion_weighted / clustered_faces
        f_purity = 1.0 - (suspicious_count / clustered_faces)
        f_merge_quality = 1.0 - (weak_clusters / max(total_multi_clusters, 1))

        expected_max_groups = max(2, n // 3)
        fragment_ratio = total_multi_clusters / expected_max_groups
        f_fragment = min(1.0, max(0.0, fragment_ratio - 1.0))

        noise_excess = max(0.0, noise_ratio - 0.20) / 0.80

        f_silhouette = 0.0
        valid_labels = labels[labels != -1]
        if 10 < n <= 2500 and len(set(valid_labels)) >= 2 and clustered_faces >= 5:
            try:
                from sklearn.metrics import silhouette_score

                mask = labels != -1
                f_silhouette = max(0.0, silhouette_score(X[mask], labels[mask], metric="cosine"))
            except Exception:
                f_silhouette = 0.0

        base = (
            0.32 * f_coverage
            + 0.28 * f_cohesion
            + 0.22 * f_purity
            + 0.10 * f_merge_quality
            + 0.08 * f_silhouette
        )
        score = base * (1.0 - 0.35 * noise_excess) * (1.0 - 0.20 * f_fragment)

        debug = {
            "coverage": round(f_coverage, 4),
            "cohesion": round(f_cohesion, 4),
            "purity": round(f_purity, 4),
            "merge_quality": round(f_merge_quality, 4),
            "silhouette": round(f_silhouette, 4),
            "noise_ratio": round(noise_ratio, 4),
            "clusters": total_multi_clusters,
            "suspicious": suspicious_count,
            "score": round(score, 4),
        }
        return score, debug

    @staticmethod
    def cluster_faces(
        faces_metadata,
        eps=None,
        min_samples=2,
        metric="cosine",
        method=DEFAULT_METHOD,
        recognition_model="arcface_r50",
    ):
        """
        Clusters faces from L2-normalized embeddings using Agglomerative Average Linkage,
        Chinese Whispers, or DBSCAN with cosine distance.
        """
        if not faces_metadata:
            return [], {}

        profile = FaceClusterer.get_model_profile(recognition_model)
        resolved_eps = profile["default_eps"] if eps is None else float(eps)
        suspicious_floor = profile["suspicious_floor"]

        X = FaceClusterer._prepare_embeddings(faces_metadata)
        labels = FaceClusterer._fit_clusters(
            X, resolved_eps, min_samples=min_samples, metric=metric, method=method
        )
        cluster_means = FaceClusterer._cluster_means(X, labels)

        # Precompute adaptive suspicious threshold once per cluster
        cluster_thresholds = {}
        for label, mean_emb in cluster_means.items():
            idxs = np.where(labels == label)[0]
            cluster_sims = X[idxs] @ mean_emb
            cluster_thresholds[label] = FaceClusterer._suspicious_threshold(
                cluster_sims, floor=suspicious_floor
            )

        clustered_groups = {}
        updated_faces = []
        next_noise_id = 1

        for idx, face in enumerate(faces_metadata):
            label = int(labels[idx])
            face_copy = face.copy()
            face_copy["is_suspicious"] = False
            face_copy["similarity"] = 1.0

            if label != -1 and label in cluster_means:
                emb = X[idx]
                mean_emb = cluster_means[label]
                sim = float(np.dot(emb, mean_emb))
                face_copy["similarity"] = sim
                if sim < cluster_thresholds[label]:
                    face_copy["is_suspicious"] = True

            if "embedding" in face_copy:
                del face_copy["embedding"]

            if label == -1:
                cluster_id = f"person_unidentified_{next_noise_id}"
                person_name = f"Người chưa biết {next_noise_id}"
                next_noise_id += 1
            else:
                cluster_id = f"person_group_{label}"
                person_name = f"Nhóm người {label + 1}"

            face_copy["cluster_id"] = cluster_id
            face_copy["person_name"] = person_name
            updated_faces.append(face_copy)

            if cluster_id not in clustered_groups:
                clustered_groups[cluster_id] = {
                    "cluster_id": cluster_id,
                    "person_name": person_name,
                    "faces": [],
                }
            clustered_groups[cluster_id]["faces"].append(face_copy)

        sorted_groups = sorted(
            clustered_groups.values(), key=lambda g: len(g["faces"]), reverse=True
        )
        sorted_groups_dict = {g["cluster_id"]: g for g in sorted_groups}
        return updated_faces, sorted_groups_dict

    @staticmethod
    def auto_tune_epsilon(
        faces_metadata,
        min_samples=2,
        verbose=True,
        eps_offset=0.0,
        method=DEFAULT_METHOD,
        recognition_model="arcface_r50",
    ):
        """
        Two-stage search for optimal clustering eps calibrated to recognition_model and method.
        """
        profile = FaceClusterer.get_model_profile(recognition_model)
        default_eps = profile["default_eps"]
        min_eps = profile["min_eps"]
        max_eps = profile["max_eps"]
        suspicious_floor = profile["suspicious_floor"]

        if not faces_metadata or len(faces_metadata) < 2:
            return default_eps

        X = FaceClusterer._prepare_embeddings(faces_metadata)
        if len(X) > AUTO_TUNE_MAX_SAMPLE:
            rng = np.random.default_rng(42)
            sample_idx = np.sort(rng.choice(len(X), size=AUTO_TUNE_MAX_SAMPLE, replace=False))
            X_tune = X[sample_idx]
        else:
            X_tune = X

        coarse_candidates = FaceClusterer._estimate_eps_candidates(
            X_tune,
            min_samples=min_samples,
            min_eps=min_eps,
            max_eps=max_eps,
            default_eps=default_eps,
        )

        best_eps = default_eps
        best_score = -1.0
        best_debug = {}

        for eps in coarse_candidates:
            labels = FaceClusterer._fit_clusters(
                X_tune, eps, min_samples=min_samples, method=method
            )
            score, debug = FaceClusterer._score_clustering(
                X_tune, labels, min_samples=min_samples, suspicious_floor=suspicious_floor
            )
            if verbose:
                logger.info(
                    "[Auto-Tune:coarse:%s] eps=%.3f score=%.4f coverage=%s purity=%s noise=%s clusters=%s",
                    method,
                    eps,
                    score,
                    debug.get("coverage"),
                    debug.get("purity"),
                    debug.get("noise_ratio"),
                    debug.get("clusters"),
                )
            if score > best_score:
                best_score = score
                best_eps = eps
                best_debug = debug

        for eps in FaceClusterer._refine_eps_candidates(
            best_eps, min_eps=min_eps, max_eps=max_eps
        ):
            if eps in coarse_candidates:
                continue
            labels = FaceClusterer._fit_clusters(
                X_tune, eps, min_samples=min_samples, method=method
            )
            score, debug = FaceClusterer._score_clustering(
                X_tune, labels, min_samples=min_samples, suspicious_floor=suspicious_floor
            )
            if verbose:
                logger.info("[Auto-Tune:fine:%s] eps=%.3f score=%.4f", method, eps, score)
            if score > best_score:
                best_score = score
                best_eps = eps
                best_debug = debug

        if eps_offset:
            best_eps = float(np.clip(best_eps + eps_offset, min_eps, max_eps))
        if verbose:
            logger.info(
                "[Auto-Tune] Done. method=%s model=%s eps=%.3f score=%.4f offset=%.3f details=%s",
                method,
                recognition_model,
                best_eps,
                best_score,
                eps_offset,
                best_debug,
            )
        return float(best_eps)

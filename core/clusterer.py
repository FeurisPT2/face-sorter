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
        "target_merge_max_eps": 0.56,
    },
    "glintr100": {
        "default_eps": 0.44,
        "min_eps": 0.28,
        "max_eps": 0.60,
        "suspicious_floor": 0.50,
        "suggest_min": 0.44,
        "suggest_max": 0.72,
        "target_merge_max_eps": 0.58,
    },
    "arcface_r100": {
        "default_eps": 0.44,
        "min_eps": 0.28,
        "max_eps": 0.60,
        "suspicious_floor": 0.50,
        "suggest_min": 0.44,
        "suggest_max": 0.72,
        "target_merge_max_eps": 0.58,
    },
    "ensemble_r100_r50": {
        "default_eps": 0.43,
        "min_eps": 0.27,
        "max_eps": 0.59,
        "suspicious_floor": 0.51,
        "suggest_min": 0.45,
        "suggest_max": 0.72,
        "target_merge_max_eps": 0.57,
    },
    "sface": {
        "default_eps": 0.58,
        "min_eps": 0.40,
        "max_eps": 0.76,
        "suspicious_floor": 0.36,
        "suggest_min": 0.30,
        "suggest_max": 0.60,
        "target_merge_max_eps": 0.70,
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
    def _extract_photo_keys(faces_metadata) -> list[str | None] | None:
        keys = [str(f.get("original_image") or "").strip() or None for f in faces_metadata]
        return keys if any(k is not None for k in keys) else None

    @staticmethod
    def _has_duplicate_photos(photo_keys: list[str | None] | None) -> bool:
        if not photo_keys:
            return False
        seen: set[str] = set()
        for pk in photo_keys:
            if pk is None:
                continue
            if pk in seen:
                return True
            seen.add(pk)
        return False

    @staticmethod
    def _apply_same_photo_dist_mask(
        dist_mat: np.ndarray,
        photo_keys: list[str | None] | None,
        penalty: float = 2.0,
    ) -> None:
        if not photo_keys:
            return
        groups: dict[str, list[int]] = {}
        for idx, pk in enumerate(photo_keys):
            if pk is not None:
                groups.setdefault(pk, []).append(idx)
        for idxs in groups.values():
            if len(idxs) < 2:
                continue
            arr = np.asarray(idxs, dtype=np.intp)
            dist_mat[np.ix_(arr, arr)] = penalty
            dist_mat[arr, arr] = 0.0

    @staticmethod
    def _extract_quality_weights(faces_metadata) -> np.ndarray | None:
        if not any(isinstance(f.get("quality"), (int, float)) for f in faces_metadata):
            return None
        return np.array(
            [
                float(np.clip(f["quality"], 0.20, 1.0))
                if isinstance(f.get("quality"), (int, float))
                else 1.0
                for f in faces_metadata
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _weighted_sum_and_centroid(
        X: np.ndarray,
        idxs: np.ndarray | list[int],
        weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if weights is None:
            s = np.sum(X[idxs], axis=0, dtype=np.float64)
        else:
            w = weights[idxs].astype(np.float64)[:, None]
            s = np.sum(X[idxs].astype(np.float64) * w, axis=0)
        norm = float(np.linalg.norm(s))
        centroid = s / norm if norm > 0.0 else s
        return s, centroid

    @staticmethod
    def _cluster_means(X, labels, weights: np.ndarray | None = None):
        cluster_means = {}
        for label in set(labels):
            if label == -1:
                continue
            idxs = np.where(labels == label)[0]
            _, mean_emb = FaceClusterer._weighted_sum_and_centroid(X, idxs, weights=weights)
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
    def _propagate_cw_labels(
        n: int,
        get_edges,
        max_iter: int,
        min_samples: int,
        photo_keys: list[str | None] | None = None,
    ) -> np.ndarray:
        labels = np.arange(n, dtype=int)
        rng = np.random.default_rng(42)
        enforce_cl = FaceClusterer._has_duplicate_photos(photo_keys)
        label_photo_counts: dict[int, dict[str, int]] = {}
        if enforce_cl and photo_keys is not None:
            for i, pk in enumerate(photo_keys):
                if pk is not None:
                    label_photo_counts[i] = {pk: 1}

        for _ in range(max_iter):
            changed = False
            order = rng.permutation(n)
            for idx in order:
                idx_int = int(idx)
                nbrs, weights = get_edges(idx_int)
                if nbrs.size == 0:
                    continue
                cur_lbl = int(labels[idx_int])
                pk = photo_keys[idx_int] if enforce_cl and photo_keys is not None else None
                weight_by_label: dict[int, float] = {}
                for nb, w in zip(nbrs, weights):
                    lbl = int(labels[nb])
                    if (
                        pk is not None
                        and lbl != cur_lbl
                        and label_photo_counts.get(lbl, {}).get(pk, 0) > 0
                    ):
                        continue
                    weight_by_label[lbl] = weight_by_label.get(lbl, 0.0) + float(w)
                if not weight_by_label:
                    continue
                best_lbl = min(
                    weight_by_label.keys(),
                    key=lambda k: (-weight_by_label[k], k),
                )
                if cur_lbl != best_lbl:
                    labels[idx_int] = best_lbl
                    changed = True
                    if pk is not None:
                        cur_map = label_photo_counts.get(cur_lbl)
                        if cur_map and pk in cur_map:
                            if cur_map[pk] <= 1:
                                del cur_map[pk]
                                if not cur_map:
                                    label_photo_counts.pop(cur_lbl, None)
                            else:
                                cur_map[pk] -= 1
                        dest_map = label_photo_counts.setdefault(best_lbl, {})
                        dest_map[pk] = dest_map.get(pk, 0) + 1
            if not changed:
                break

        return FaceClusterer._normalize_labels(labels, min_samples=min_samples)

    @staticmethod
    def _fit_chinese_whispers(
        X,
        eps: float,
        min_samples: int = 2,
        max_iter: int = 25,
        top_k: int = 64,
        sparse_threshold: int = SPARSE_CW_THRESHOLD,
        photo_keys: list[str | None] | None = None,
        reciprocal_boost: bool = True,
        asymmetric_damp: float = 0.35,
    ) -> np.ndarray:
        n = len(X)
        if n < 2:
            return np.full(n, -1, dtype=int)

        X32 = np.asarray(X, dtype=np.float32)
        sim_thresh = float(1.0 - float(eps))
        enforce_cl = FaceClusterer._has_duplicate_photos(photo_keys)

        if n <= sparse_threshold:
            S = np.clip(X32 @ X32.T, -1.0, 1.0)
            np.fill_diagonal(S, -1.0)
            W = np.where(S >= sim_thresh, np.maximum(S, 0.0) ** 2, 0.0)
            if enforce_cl and photo_keys is not None:
                groups: dict[str, list[int]] = {}
                for idx, pk in enumerate(photo_keys):
                    if pk is not None:
                        groups.setdefault(pk, []).append(idx)
                for idxs in groups.values():
                    if len(idxs) >= 2:
                        arr = np.asarray(idxs, dtype=np.intp)
                        W[np.ix_(arr, arr)] = 0.0

            def _dense_edges(i: int):
                row = W[i]
                nbrs = np.where(row > 0)[0]
                return nbrs, row[nbrs]

            return FaceClusterer._propagate_cw_labels(
                n, _dense_edges, max_iter=max_iter, min_samples=min_samples, photo_keys=photo_keys
            )

        # Memory-bounded sparse k-NN graph construction in chunks
        adj_indices: list[np.ndarray] = [np.empty(0, dtype=np.int32)] * n
        adj_weights: list[np.ndarray] = [np.empty(0, dtype=np.float32)] * n
        chunk_size = 1024
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            sims = np.clip(X32[start:end] @ X32.T, -1.0, 1.0)
            for local_i in range(end - start):
                global_i = start + local_i
                row = sims[local_i]
                row[global_i] = -1.0
                nbrs = np.where(row >= sim_thresh)[0]
                if enforce_cl and photo_keys is not None and photo_keys[global_i] is not None and nbrs.size > 0:
                    pk_i = photo_keys[global_i]
                    nbrs = np.array([nb for nb in nbrs if photo_keys[int(nb)] != pk_i], dtype=nbrs.dtype)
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

        if reciprocal_boost:
            nbr_sets = [set(arr.tolist()) for arr in adj_indices]
            damp_f32 = np.float32(asymmetric_damp)
            for i in range(n):
                nbrs_i = adj_indices[i]
                if nbrs_i.size == 0:
                    continue
                set_i = nbr_sets[i]
                w_i = adj_weights[i]
                len_i = len(set_i)
                for p, nb in enumerate(nbrs_i):
                    nb_int = int(nb)
                    set_nb = nbr_sets[nb_int]
                    if i in set_nb:
                        shared = len(set_i.intersection(set_nb))
                        union = len_i + len(set_nb) - shared
                        jacc = shared / max(union, 1)
                        w_i[p] *= np.float32(1.25 + 0.75 * jacc)
                    else:
                        w_i[p] *= damp_f32
            del nbr_sets

        return FaceClusterer._propagate_cw_labels(
            n,
            lambda i: (adj_indices[i], adj_weights[i]),
            max_iter=max_iter,
            min_samples=min_samples,
            photo_keys=photo_keys,
        )

    @staticmethod
    def _compute_rerank_distance(
        X,
        k1: int = 20,
        k2: int = 6,
        lambda_value: float = 0.55,
        photo_keys: list[str | None] | None = None,
    ) -> np.ndarray:
        """
        Compute k-reciprocal re-ranked pairwise distance matrix (Zhong et al.)
        blending generalized Jaccard neighbor overlap with original cosine distance.
        """
        n = len(X)
        X32 = np.asarray(X, dtype=np.float32)
        orig_dist = np.clip(1.0 - (X32 @ X32.T), 0.0, 2.0).astype(np.float32)
        np.fill_diagonal(orig_dist, 0.0)
        has_cl = FaceClusterer._has_duplicate_photos(photo_keys)
        if has_cl:
            FaceClusterer._apply_same_photo_dist_mask(orig_dist, photo_keys, penalty=2.0)
        if n < 6:
            return orig_dist

        k1_eff = min(int(k1), max(3, n // 4), n - 1)
        k2_eff = min(int(k2), max(2, k1_eff // 2), n - 1)
        half_k1 = max(2, int(round(k1_eff / 2.0)))

        initial_rank = np.argsort(orig_dist, axis=1)
        top_k1_sets = [set(initial_rank[idx, : k1_eff + 1].tolist()) for idx in range(n)]
        top_half_sets = [set(initial_rank[idx, : half_k1 + 1].tolist()) for idx in range(n)]

        V = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            pk_i = photo_keys[i] if has_cl and photo_keys is not None else None
            k_reciprocal_i = [
                c
                for c in initial_rank[i, : k1_eff + 1].tolist()
                if i in top_k1_sets[c] and (pk_i is None or c == i or photo_keys[c] != pk_i)
            ]
            k_rec_set = set(k_reciprocal_i)
            expansion = set(k_rec_set)

            for cand in k_reciprocal_i:
                cand_rec = [c for c in top_half_sets[cand] if cand in top_half_sets[c]]
                if cand_rec and len(k_rec_set.intersection(cand_rec)) > (2.0 / 3.0) * len(cand_rec):
                    if pk_i is not None and photo_keys is not None:
                        expansion.update(c for c in cand_rec if c == i or photo_keys[c] != pk_i)
                    else:
                        expansion.update(cand_rec)

            exp_idx = np.fromiter(expansion, dtype=np.int32)
            weights = np.exp(-orig_dist[i, exp_idx]).astype(np.float32)
            w_sum = float(np.sum(weights))
            if w_sum > 0.0:
                V[i, exp_idx] = weights / w_sum

        V_qe = np.zeros_like(V)
        for i in range(n):
            qe_row = np.mean(V[initial_rank[i, :k2_eff]], axis=0)
            q_sum = float(np.sum(qe_row))
            if q_sum > 0.0:
                V_qe[i] = qe_row / q_sum

        nz_rows = [np.where(V_qe[:, j] > 0.0)[0] for j in range(n)]
        jaccard_dist = np.ones((n, n), dtype=np.float32)
        for i in range(n):
            nz_cols = np.where(V_qe[i] > 0.0)[0]
            if nz_cols.size == 0:
                continue
            temp_min = np.zeros(n, dtype=np.float32)
            for j in nz_cols:
                rows = nz_rows[j]
                temp_min[rows] += np.minimum(V_qe[i, j], V_qe[rows, j])
            jaccard_dist[i] = 1.0 - temp_min / np.maximum(2.0 - temp_min, 1e-6)

        jaccard_dist = 0.5 * (jaccard_dist + jaccard_dist.T)
        final_dist = (1.0 - float(lambda_value)) * jaccard_dist + float(lambda_value) * orig_dist
        final_dist = np.clip(final_dist, 0.0, 2.0).astype(np.float32)
        np.fill_diagonal(final_dist, 0.0)
        if has_cl:
            FaceClusterer._apply_same_photo_dist_mask(final_dist, photo_keys, penalty=2.0)
        return final_dist

    @staticmethod
    def _fit_clusters(
        X,
        eps: float,
        min_samples: int = 2,
        metric: str = "cosine",
        method: str = DEFAULT_METHOD,
        precomputed_dist: np.ndarray | None = None,
        photo_keys: list[str | None] | None = None,
    ) -> np.ndarray:
        n = len(X)
        if n == 0:
            return np.array([], dtype=int)

        if method == "dbscan":
            return FaceClusterer._fit_dbscan(X, eps, min_samples=min_samples, metric=metric)

        if method == "chinese_whispers":
            return FaceClusterer._fit_chinese_whispers(
                X, eps, min_samples=min_samples, photo_keys=photo_keys
            )

        if n < 2:
            return np.full(n, -1, dtype=int)

        if n > LARGE_N_AGGLOMERATIVE_LIMIT:
            logger.info(
                "Large dataset (%d faces > %d); switching %s to OOM-safe sparse Chinese Whispers.",
                n,
                LARGE_N_AGGLOMERATIVE_LIMIT,
                method,
            )
            return FaceClusterer._fit_chinese_whispers(
                X,
                eps,
                min_samples=min_samples,
                photo_keys=photo_keys,
                asymmetric_damp=0.25 if method == "rerank" else 0.35,
            )

        has_cl = FaceClusterer._has_duplicate_photos(photo_keys)

        if method == "rerank" and n >= 6:
            dist_mat = (
                precomputed_dist.copy()
                if precomputed_dist is not None
                else FaceClusterer._compute_rerank_distance(X, photo_keys=photo_keys)
            )
            if has_cl:
                dist_mat = dist_mat.astype(np.float64, copy=False)
                FaceClusterer._apply_same_photo_dist_mask(dist_mat, photo_keys, penalty=1e8)
            agg = AgglomerativeClustering(
                n_clusters=None,
                metric="precomputed",
                linkage="average",
                distance_threshold=float(eps),
            )
            raw_labels = agg.fit_predict(dist_mat)
            return FaceClusterer._normalize_labels(raw_labels, min_samples=min_samples)

        if has_cl and metric == "cosine":
            X64 = np.asarray(X, dtype=np.float64)
            dist_mat = np.clip(1.0 - (X64 @ X64.T), 0.0, 2.0)
            np.fill_diagonal(dist_mat, 0.0)
            FaceClusterer._apply_same_photo_dist_mask(dist_mat, photo_keys, penalty=1e8)
            agg = AgglomerativeClustering(
                n_clusters=None,
                metric="precomputed",
                linkage="average",
                distance_threshold=float(eps),
            )
            raw_labels = agg.fit_predict(dist_mat)
            return FaceClusterer._normalize_labels(raw_labels, min_samples=min_samples)

        # Default: Agglomerative Clustering with average cosine linkage (prevents chaining)
        agg = AgglomerativeClustering(
            n_clusters=None,
            metric=metric,
            linkage="average",
            distance_threshold=float(eps),
        )
        raw_labels = agg.fit_predict(X)
        return FaceClusterer._normalize_labels(raw_labels, min_samples=min_samples)

    @staticmethod
    def _merge_similar_clusters(
        X,
        labels: np.ndarray,
        merge_dist_threshold: float,
        target_people: int | None = None,
        target_max_dist: float | None = None,
        photo_keys: list[str | None] | None = None,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Merge split sub-clusters using quality-weighted L2-normalized centroid cosine
        distance while respecting same-photo cannot-link constraints.
        """
        valid_cids = sorted({int(lbl) for lbl in labels if int(lbl) != -1})
        k = len(valid_cids)
        if k <= 1:
            return labels

        cid_to_members: list[list[int]] = [
            np.where(labels == cid)[0].tolist() for cid in valid_cids
        ]
        cluster_photos: list[set[str]] | None = (
            [
                {photo_keys[idx] for idx in idxs if photo_keys[idx] is not None}
                for idxs in cid_to_members
            ]
            if photo_keys is not None
            else None
        )
        dim = X.shape[1]
        sums = np.zeros((k, dim), dtype=np.float64)
        centroids = np.zeros((k, dim), dtype=np.float64)
        for i, idxs in enumerate(cid_to_members):
            sums[i], centroids[i] = FaceClusterer._weighted_sum_and_centroid(
                X, idxs, weights=weights
            )

        S = np.clip(centroids @ centroids.T, -1.0, 1.0)
        np.fill_diagonal(S, -2.0)
        active = np.ones(k, dtype=bool)
        active_count = k

        effective_target_cap = max(
            float(merge_dist_threshold),
            float(target_max_dist if target_max_dist is not None else merge_dist_threshold),
        )

        while active_count > 1:
            flat_idx = int(np.argmax(S))
            a, b = divmod(flat_idx, k)
            best_sim = float(S[a, b])
            if best_sim <= -1.5:
                break
            dist = 1.0 - best_sim
            allow_standard = dist <= float(merge_dist_threshold)
            allow_target = (
                target_people is not None
                and target_people >= 1
                and active_count > target_people
                and dist <= effective_target_cap
            )
            if not (allow_standard or allow_target):
                break

            if (
                cluster_photos is not None
                and cluster_photos[a]
                and cluster_photos[b]
                and not cluster_photos[a].isdisjoint(cluster_photos[b])
            ):
                S[a, b] = -2.0
                S[b, a] = -2.0
                continue

            if len(cid_to_members[a]) < len(cid_to_members[b]):
                a, b = b, a

            cid_to_members[a].extend(cid_to_members[b])
            cid_to_members[b] = []
            if cluster_photos is not None:
                cluster_photos[a].update(cluster_photos[b])
                cluster_photos[b].clear()
            sums[a] = sums[a] + sums[b]
            norm = float(np.linalg.norm(sums[a]))
            centroids[a] = sums[a] / norm if norm > 0 else sums[a]

            active[b] = False
            active_count -= 1
            S[b, :] = -2.0
            S[:, b] = -2.0

            new_sims = np.clip(centroids @ centroids[a], -1.0, 1.0)
            new_sims[~active] = -2.0
            new_sims[a] = -2.0
            S[a, :] = new_sims
            S[:, a] = new_sims

        out = np.full(len(labels), -1, dtype=int)
        for slot_id, members in enumerate(cid_to_members):
            if active[slot_id]:
                for idx in members:
                    out[idx] = slot_id
        return out

    @staticmethod
    def _assign_borderline_noise(
        X,
        labels: np.ndarray,
        max_dist: float,
        min_margin: float = 0.05,
        photo_keys: list[str | None] | None = None,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Rescue singleton/noise faces (-1) that are within max_dist of a quality-weighted
        normalized cluster centroid, unambiguously closer than the runner-up cluster, and
        do not violate same-photo cannot-link constraints.
        """
        noise_idxs = np.where(labels == -1)[0]
        cids = sorted({int(lbl) for lbl in labels if int(lbl) != -1})
        if len(noise_idxs) == 0 or len(cids) == 0:
            return labels

        centroids = np.zeros((len(cids), X.shape[1]), dtype=np.float64)
        cluster_photos: list[set[str]] | None = [] if photo_keys is not None else None
        for i, cid in enumerate(cids):
            idxs = np.where(labels == cid)[0]
            _, centroids[i] = FaceClusterer._weighted_sum_and_centroid(
                X, idxs, weights=weights
            )
            if cluster_photos is not None and photo_keys is not None:
                cluster_photos.append({photo_keys[idx] for idx in idxs if photo_keys[idx] is not None})

        sims = np.clip(X[noise_idxs].astype(np.float64) @ centroids.T, -1.0, 1.0)
        order = np.argsort(-np.max(sims, axis=1))
        out = labels.copy()
        num_clusters = len(cids)
        for row_idx in order:
            row_i = int(row_idx)
            sample_idx = int(noise_idxs[row_i])
            row = sims[row_i].copy()
            pk = photo_keys[sample_idx] if photo_keys is not None else None
            if pk is not None and cluster_photos is not None:
                for ci in range(num_clusters):
                    if pk in cluster_photos[ci]:
                        row[ci] = -2.0

            k1 = int(np.argmax(row))
            s1 = float(row[k1])
            if s1 <= -1.5:
                continue
            valid_count = int(np.sum(row > -1.5))
            if valid_count <= 1:
                s2 = -1.0
            else:
                part = np.partition(row, -2)
                s2 = float(part[-2])
            if (1.0 - s1) <= float(max_dist) and (s1 - s2) >= float(min_margin):
                out[sample_idx] = cids[k1]
                if pk is not None and cluster_photos is not None:
                    cluster_photos[k1].add(pk)
        return out

    @staticmethod
    def _postprocess_labels(
        X,
        labels: np.ndarray,
        eps: float,
        min_samples: int = 2,
        target_people: int | None = None,
        target_max_dist: float | None = None,
        photo_keys: list[str | None] | None = None,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        merged = FaceClusterer._merge_similar_clusters(
            X,
            labels,
            merge_dist_threshold=float(eps),
            target_people=target_people,
            target_max_dist=target_max_dist,
            photo_keys=photo_keys,
            weights=weights,
        )
        rescued = FaceClusterer._assign_borderline_noise(
            X,
            merged,
            max_dist=float(eps),
            min_margin=0.05,
            photo_keys=photo_keys,
            weights=weights,
        )
        return FaceClusterer._normalize_labels(rescued, min_samples=min_samples)

    @staticmethod
    def _fit_and_consolidate(
        X,
        eps: float,
        min_samples: int = 2,
        metric: str = "cosine",
        method: str = DEFAULT_METHOD,
        target_people: int | None = None,
        target_max_dist: float | None = None,
        precomputed_dist: np.ndarray | None = None,
        photo_keys: list[str | None] | None = None,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        raw_labels = FaceClusterer._fit_clusters(
            X,
            eps,
            min_samples=min_samples,
            metric=metric,
            method=method,
            precomputed_dist=precomputed_dist,
            photo_keys=photo_keys,
        )
        return FaceClusterer._postprocess_labels(
            X,
            raw_labels,
            eps=eps,
            min_samples=min_samples,
            target_people=target_people,
            target_max_dist=target_max_dist,
            photo_keys=photo_keys,
            weights=weights,
        )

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
        target_people: int | None = None,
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
        if target_people is not None and target_people >= 1:
            diff_ratio = abs(total_multi_clusters - target_people) / max(target_people, 1)
            target_penalty = min(0.70, 0.55 * diff_ratio)
            score = score * (1.0 - target_penalty)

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
        target_people: int | None = None,
        group_unidentified: bool = False,
    ):
        """
        Clusters faces from L2-normalized embeddings using Agglomerative Average Linkage,
        Chinese Whispers, or DBSCAN with cosine distance, followed by centroid consolidation.
        """
        if not faces_metadata:
            return [], {}

        profile = FaceClusterer.get_model_profile(recognition_model)
        resolved_eps = profile["default_eps"] if eps is None else float(eps)
        suspicious_floor = profile["suspicious_floor"]

        X = FaceClusterer._prepare_embeddings(faces_metadata)
        photo_keys = FaceClusterer._extract_photo_keys(faces_metadata)
        weights = FaceClusterer._extract_quality_weights(faces_metadata)
        labels = FaceClusterer._fit_and_consolidate(
            X,
            resolved_eps,
            min_samples=min_samples,
            metric=metric,
            method=method,
            target_people=target_people,
            target_max_dist=profile["target_merge_max_eps"],
            photo_keys=photo_keys,
            weights=weights,
        )
        cluster_means = FaceClusterer._cluster_means(X, labels, weights=weights)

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
                if group_unidentified:
                    cluster_id = "person_unidentified"
                    person_name = "Chưa xác định (ảnh lẻ)"
                else:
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

        # Place best-quality frontal representative face first in each non-unidentified group
        for grp in clustered_groups.values():
            cid = grp["cluster_id"]
            if cid != "person_unidentified" and len(grp["faces"]) > 1:
                grp["faces"].sort(
                    key=lambda f: (
                        bool(f.get("is_suspicious", False)),
                        -(0.55 * float(f.get("quality", 0.5)) + 0.45 * float(f.get("similarity", 0.0))),
                    )
                )

        sorted_groups = sorted(
            clustered_groups.values(),
            key=lambda g: (g["cluster_id"] == "person_unidentified", -len(g["faces"])),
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
        target_people: int | None = None,
    ):
        """
        Two-stage search for optimal clustering eps calibrated to recognition_model and method.
        """
        profile = FaceClusterer.get_model_profile(recognition_model)
        default_eps = profile["default_eps"]
        min_eps = profile["min_eps"]
        max_eps = profile["max_eps"]
        target_max_eps = profile["target_merge_max_eps"]
        search_max_eps = max(max_eps, target_max_eps) if target_people is not None else max_eps
        suspicious_floor = profile["suspicious_floor"]

        if not faces_metadata or len(faces_metadata) < 2:
            return default_eps

        X = FaceClusterer._prepare_embeddings(faces_metadata)
        photo_keys = FaceClusterer._extract_photo_keys(faces_metadata)
        weights = FaceClusterer._extract_quality_weights(faces_metadata)
        if len(X) > AUTO_TUNE_MAX_SAMPLE:
            rng = np.random.default_rng(42)
            sample_idx = np.sort(rng.choice(len(X), size=AUTO_TUNE_MAX_SAMPLE, replace=False))
            X_tune = X[sample_idx]
            photo_keys_tune = [photo_keys[int(i)] for i in sample_idx] if photo_keys is not None else None
            weights_tune = weights[sample_idx] if weights is not None else None
        else:
            X_tune = X
            photo_keys_tune = photo_keys
            weights_tune = weights

        coarse_candidates = FaceClusterer._estimate_eps_candidates(
            X_tune,
            min_samples=min_samples,
            min_eps=min_eps,
            max_eps=search_max_eps,
            default_eps=default_eps,
        )

        best_eps = default_eps
        best_score = -1.0
        best_debug = {}
        precomputed_dist = (
            FaceClusterer._compute_rerank_distance(X_tune, photo_keys=photo_keys_tune)
            if method == "rerank" and 6 <= len(X_tune) <= LARGE_N_AGGLOMERATIVE_LIMIT
            else None
        )

        for eps in coarse_candidates:
            labels = FaceClusterer._fit_and_consolidate(
                X_tune,
                eps,
                min_samples=min_samples,
                method=method,
                target_people=target_people,
                target_max_dist=target_max_eps,
                precomputed_dist=precomputed_dist,
                photo_keys=photo_keys_tune,
                weights=weights_tune,
            )
            score, debug = FaceClusterer._score_clustering(
                X_tune,
                labels,
                min_samples=min_samples,
                suspicious_floor=suspicious_floor,
                target_people=target_people,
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
            best_eps, min_eps=min_eps, max_eps=search_max_eps
        ):
            if eps in coarse_candidates:
                continue
            labels = FaceClusterer._fit_and_consolidate(
                X_tune,
                eps,
                min_samples=min_samples,
                method=method,
                target_people=target_people,
                target_max_dist=target_max_eps,
                precomputed_dist=precomputed_dist,
                photo_keys=photo_keys_tune,
                weights=weights_tune,
            )
            score, debug = FaceClusterer._score_clustering(
                X_tune,
                labels,
                min_samples=min_samples,
                suspicious_floor=suspicious_floor,
                target_people=target_people,
            )
            if verbose:
                logger.info("[Auto-Tune:fine:%s] eps=%.3f score=%.4f", method, eps, score)
            if score > best_score:
                best_score = score
                best_eps = eps
                best_debug = debug

        if eps_offset:
            best_eps = float(np.clip(best_eps + eps_offset, min_eps, search_max_eps))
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

    @staticmethod
    def _is_default_group_name(name: str) -> bool:
        return not name or name.startswith(("Nhóm người", "Người chưa", "Chưa xác định"))

    @staticmethod
    def assign_unidentified_multiview(
        faces_metadata,
        clustered_groups: dict,
        recognition_model: str = "arcface_r50",
        min_similarity: float | None = None,
        min_margin: float = 0.04,
        named_only: bool | None = None,
    ) -> dict:
        """
        Semi-supervised multi-view re-assignment of unidentified faces to named groups
        (or anchor groups with >= 3 faces) using 0.65 * centroid_sim + 0.35 * top3_mean_sim.
        """
        profile = FaceClusterer.get_model_profile(recognition_model)
        sim_thresh = (
            float(min_similarity)
            if min_similarity is not None
            else max(0.36, float(profile["suspicious_floor"]) - 0.03)
        )

        emb_map: dict[str, np.ndarray] = {}
        photo_map: dict[str, str | None] = {}
        quality_map: dict[str, float] = {}
        for face in faces_metadata:
            fid = face["id"]
            pk = str(face.get("original_image") or "").strip() or None
            if pk is not None:
                photo_map[fid] = pk
            q_val = face.get("quality")
            if isinstance(q_val, (int, float)):
                quality_map[fid] = float(np.clip(q_val, 0.20, 1.0))
            emb = face.get("embedding")
            if not emb:
                continue
            vec = np.asarray(emb, dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                emb_map[fid] = vec / norm

        unid_faces: list[str] = []
        non_unid_groups: list[dict] = []
        for grp in clustered_groups.values():
            cid = grp.get("cluster_id", "")
            for f in grp.get("faces", []):
                if f["id"] not in photo_map:
                    pk_grp = str(f.get("original_image") or "").strip() or None
                    if pk_grp is not None:
                        photo_map[f["id"]] = pk_grp
            if cid == "person_unidentified" or cid.startswith("person_unidentified_"):
                for f in grp.get("faces", []):
                    if f["id"] in emb_map:
                        unid_faces.append(f["id"])
            else:
                non_unid_groups.append(grp)

        named_groups = [
            grp
            for grp in non_unid_groups
            if not FaceClusterer._is_default_group_name(str(grp.get("person_name", "")).strip())
        ]

        if named_only is True:
            mode = "named"
            targets = named_groups
        elif named_only is False:
            mode = "anchors"
            targets = [grp for grp in non_unid_groups if len(grp.get("faces", [])) >= 3]
        else:
            if len(named_groups) >= 2:
                mode = "named"
                targets = named_groups
            else:
                mode = "anchors"
                targets = [grp for grp in non_unid_groups if len(grp.get("faces", [])) >= 3]

        if not unid_faces or not targets:
            return {
                "assignments": {},
                "mode": mode,
                "target_groups_count": len(targets),
                "total_unidentified": len(unid_faces),
            }

        target_entries = []
        for grp in targets:
            grp_faces = grp.get("faces", [])
            valid_fids = [f["id"] for f in grp_faces if f["id"] in emb_map]
            if not valid_fids:
                continue
            mat = np.stack([emb_map[fid] for fid in valid_fids], axis=0).astype(np.float32)
            w_arr = np.array([quality_map.get(fid, 1.0) for fid in valid_fids], dtype=np.float32)[:, None]
            centroid = np.sum(mat * w_arr, axis=0)
            c_norm = float(np.linalg.norm(centroid))
            if c_norm > 0.0:
                centroid = centroid / c_norm
            photos = {photo_map[f["id"]] for f in grp_faces if photo_map.get(f["id"]) is not None}
            target_entries.append(
                {
                    "cluster_id": grp["cluster_id"],
                    "person_name": grp.get("person_name", ""),
                    "mat": mat,
                    "centroid": centroid,
                    "photos": photos,
                }
            )

        if not target_entries:
            return {
                "assignments": {},
                "mode": mode,
                "target_groups_count": 0,
                "total_unidentified": len(unid_faces),
            }

        scored_unid = []
        for fid in unid_faces:
            x = emb_map[fid]
            pk = photo_map.get(fid)
            candidates = []
            for entry in target_entries:
                if entry["centroid"].shape != x.shape:
                    continue
                if pk is not None and pk in entry["photos"]:
                    continue
                c_sim = float(np.dot(x, entry["centroid"]))
                face_sims = entry["mat"] @ x
                top_k = min(3, len(face_sims))
                if top_k < len(face_sims):
                    top_mean = float(np.mean(np.partition(face_sims, -top_k)[-top_k:]))
                else:
                    top_mean = float(np.mean(face_sims))
                score = 0.65 * c_sim + 0.35 * top_mean
                candidates.append((score, entry))
            if not candidates:
                continue
            candidates.sort(key=lambda item: item[0], reverse=True)
            scored_unid.append((candidates[0][0], fid, pk, candidates))

        scored_unid.sort(key=lambda item: item[0], reverse=True)
        assignments: dict[str, dict] = {}
        for _, fid, pk, candidates in scored_unid:
            valid = [
                (score, entry)
                for score, entry in candidates
                if pk is None or pk not in entry["photos"]
            ]
            if not valid:
                continue
            best_score, best_target = valid[0]
            effective_second = -1.0 if len(valid) == 1 else valid[1][0]
            if best_score >= sim_thresh and (best_score - effective_second) >= float(min_margin):
                assignments[fid] = {
                    "cluster_id": best_target["cluster_id"],
                    "person_name": best_target["person_name"],
                    "score": round(best_score, 4),
                }
                if pk is not None:
                    best_target["photos"].add(pk)

        return {
            "assignments": assignments,
            "mode": mode,
            "target_groups_count": len(target_entries),
            "total_unidentified": len(unid_faces),
        }

import json
import os
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

# Gray zone for ArcFace centroid similarity — likely split of same person
SUGGEST_SIM_MIN = 0.46
SUGGEST_SIM_MAX = 0.72
EPS_OFFSET_MIN = -0.08
EPS_OFFSET_MAX = 0.08


class FaceLearningStore:
    """Persistent pairwise feedback (must-link / cannot-link) for clustering."""

    def __init__(self, data_path: Path):
        self.data_path = Path(data_path)
        self.data_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._data = self._load()

    @staticmethod
    def _empty_data() -> dict:
        return {
            "must_link": [],
            "cannot_link": [],
            "dismissed": [],
            "scoped_rules": {},
            "face_must_link": {},
            "face_cannot_link": {},
            "feedback": [],
            "eps_offset": 0.0,
            "person_prototypes": [],
        }

    def _load(self) -> dict:
        base = self._empty_data()
        if self.data_path.exists():
            try:
                with open(self.data_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    base.update(loaded)
                    return base
            except (json.JSONDecodeError, OSError):
                pass
        return base

    def save(self):
        with self._lock:
            tmp_path = self.data_path.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self._data, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.data_path)

    @staticmethod
    def pair_key(cluster_a: str, cluster_b: str) -> str:
        a, b = sorted([cluster_a, cluster_b])
        return f"{a}::{b}"

    @staticmethod
    def face_signature(face: dict) -> str:
        """Stable identifier for a detected face across re-clustering runs."""
        orig = str(face.get("original_image", ""))
        bbox = face.get("bbox", [])
        return f"{orig}|{bbox}"

    @staticmethod
    def _normalize_scope(session_scope: str) -> str:
        if not session_scope:
            return ""
        try:
            return str(Path(session_scope).resolve())
        except OSError:
            return str(session_scope)

    def _scope_bucket(self, session_scope: str, create: bool = False) -> Optional[dict]:
        scope = self._normalize_scope(session_scope)
        if not scope:
            return None
        scoped = self._data.setdefault("scoped_rules", {})
        if scope not in scoped and create:
            scoped[scope] = {"must_link": [], "cannot_link": [], "dismissed": []}
        return scoped.get(scope)

    def _pair_list(self, field: str, session_scope: str = "") -> set:
        with self._lock:
            scope = self._normalize_scope(session_scope)
            if scope:
                bucket = self._scope_bucket(scope, create=False)
                if bucket is not None:
                    return set(bucket.get(field, []))
                return set()
            return set(self._data.get(field, []))

    def is_cannot_link(
        self,
        cluster_a: str,
        cluster_b: str,
        session_scope: str = "",
        sigs_a: Optional[set] = None,
        sigs_b: Optional[set] = None,
    ) -> bool:
        with self._lock:
            key = self.pair_key(cluster_a, cluster_b)
            if key in self._pair_list("cannot_link", session_scope=session_scope):
                return True
            scope = self._normalize_scope(session_scope)
            if scope and sigs_a and sigs_b:
                face_cannot = set(self._data.get("face_cannot_link", {}).get(scope, []))
                for sa in sigs_a:
                    for sb in sigs_b:
                        if self.pair_key(sa, sb) in face_cannot:
                            return True
            return False

    def is_dismissed(self, cluster_a: str, cluster_b: str, session_scope: str = "") -> bool:
        with self._lock:
            return self.pair_key(cluster_a, cluster_b) in self._pair_list(
                "dismissed", session_scope=session_scope
            )

    def is_must_link(
        self,
        cluster_a: str,
        cluster_b: str,
        session_scope: str = "",
        sigs_a: Optional[set] = None,
        sigs_b: Optional[set] = None,
    ) -> bool:
        with self._lock:
            key = self.pair_key(cluster_a, cluster_b)
            if key in self._pair_list("must_link", session_scope=session_scope):
                return True
            scope = self._normalize_scope(session_scope)
            if scope and sigs_a and sigs_b:
                face_must = set(self._data.get("face_must_link", {}).get(scope, []))
                for sa in sigs_a:
                    for sb in sigs_b:
                        if self.pair_key(sa, sb) in face_must:
                            return True
            return False

    def get_eps_offset(self) -> float:
        with self._lock:
            return float(self._data.get("eps_offset", 0.0))

    def get_stats(self) -> dict:
        with self._lock:
            scoped = self._data.get("scoped_rules", {})
            must_count = len(self._data.get("must_link", [])) + sum(
                len(b.get("must_link", [])) for b in scoped.values()
            )
            cannot_count = len(self._data.get("cannot_link", [])) + sum(
                len(b.get("cannot_link", [])) for b in scoped.values()
            )
            return {
                "must_link_count": must_count,
                "cannot_link_count": cannot_count,
                "feedback_count": len(self._data.get("feedback", [])),
                "eps_offset": round(self.get_eps_offset(), 4),
                "prototype_count": len(self._data.get("person_prototypes", [])),
            }

    def clear_all(self):
        """Xóa toàn bộ dữ liệu học (must/cannot link, feedback, prototypes, eps offset)."""
        with self._lock:
            self._data = self._empty_data()
            self.save()

    def record_feedback(
        self,
        cluster_a: str,
        cluster_b: str,
        *,
        same: Optional[bool],
        similarity: float,
        skipped: bool = False,
        session_scope: str = "",
        faces_a: Optional[list] = None,
        faces_b: Optional[list] = None,
    ):
        with self._lock:
            key = self.pair_key(cluster_a, cluster_b)
            scope = self._normalize_scope(session_scope)
            entry = {
                "pair": key,
                "cluster_a": cluster_a,
                "cluster_b": cluster_b,
                "same": same,
                "similarity": round(float(similarity), 4),
                "skipped": skipped,
                "scope": scope,
                "ts": int(time.time()),
            }
            self._data.setdefault("feedback", []).append(entry)
            # Keep last 500 feedback entries
            if len(self._data["feedback"]) > 500:
                self._data["feedback"] = self._data["feedback"][-500:]

            if scope:
                target = self._scope_bucket(scope, create=True)
            else:
                target = self._data

            dismissed = set(target.get("dismissed", []))
            must = set(target.get("must_link", []))
            cannot = set(target.get("cannot_link", []))

            if skipped:
                dismissed.add(key)
            elif same is True:
                must.add(key)
                cannot.discard(key)
                dismissed.discard(key)
            elif same is False:
                cannot.add(key)
                must.discard(key)
                dismissed.discard(key)

            target["dismissed"] = sorted(dismissed)
            target["must_link"] = sorted(must)
            target["cannot_link"] = sorted(cannot)

            # Persist face-signature-level links when scoped & faces are provided
            if scope and faces_a and faces_b and not skipped and same is not None:
                sig_a = self.face_signature(faces_a[0])
                sig_b = self.face_signature(faces_b[0])
                sig_pair = self.pair_key(sig_a, sig_b)
                f_must_map = self._data.setdefault("face_must_link", {})
                f_cannot_map = self._data.setdefault("face_cannot_link", {})
                f_must = set(f_must_map.get(scope, []))
                f_cannot = set(f_cannot_map.get(scope, []))
                if same is True:
                    f_must.add(sig_pair)
                    f_cannot.discard(sig_pair)
                else:
                    f_cannot.add(sig_pair)
                    f_must.discard(sig_pair)
                f_must_map[scope] = sorted(f_must)
                f_cannot_map[scope] = sorted(f_cannot)

            self._recompute_eps_offset()
            self.save()
            return entry

    def _recompute_eps_offset(self):
        """Derive DBSCAN eps nudge from confirmed same/different answers."""
        feedback = [
            f
            for f in self._data.get("feedback", [])
            if not f.get("skipped") and f.get("same") is not None
        ]
        if not feedback:
            self._data["eps_offset"] = 0.0
            return

        offset = 0.0
        recent = feedback[-80:]
        for item in recent:
            sim = float(item.get("similarity", 0.5))
            if item["same"]:
                # Split clusters but user says same → loosen clustering
                if sim >= 0.48:
                    offset += 0.008 + max(0.0, 0.58 - sim) * 0.04
            else:
                # Merged visually similar but user says different → tighten
                if sim >= 0.44:
                    offset -= 0.010 + max(0.0, sim - 0.50) * 0.05

        offset = float(np.clip(offset, EPS_OFFSET_MIN, EPS_OFFSET_MAX))
        self._data["eps_offset"] = round(offset, 4)

    def add_person_prototype(
        self, person_name: str, embedding: list, recognition_model: str = ""
    ):
        """Remember named person embedding for future scans (lightweight memory)."""
        if not person_name or not embedding:
            return
        vec = np.array(embedding, dtype=np.float64)
        norm = np.linalg.norm(vec)
        if norm <= 0:
            return
        dim = int(vec.shape[0])
        vec_list = (vec / norm).tolist()

        with self._lock:
            prototypes = self._data.setdefault("person_prototypes", [])
            for proto in prototypes:
                proto_dim = proto.get("dim") or len(proto.get("embedding", []))
                if proto.get("name") == person_name and proto_dim == dim:
                    old = np.array(proto["embedding"], dtype=np.float64)
                    merged = old + np.array(vec_list, dtype=np.float64)
                    merged = merged / (np.linalg.norm(merged) + 1e-9)
                    proto["embedding"] = merged.tolist()
                    proto["dim"] = dim
                    if recognition_model:
                        proto["model"] = recognition_model
                    proto["updated_at"] = int(time.time())
                    self.save()
                    return

            prototypes.append(
                {
                    "name": person_name,
                    "embedding": vec_list,
                    "dim": dim,
                    "model": recognition_model,
                    "updated_at": int(time.time()),
                }
            )
            if len(prototypes) > 200:
                self._data["person_prototypes"] = prototypes[-200:]
            self.save()

    def get_must_link_components(self, session_scope: str = "") -> dict:
        """Union-find: cluster_id -> representative cluster_id for the given scope."""
        with self._lock:
            scope = self._normalize_scope(session_scope)
            if scope:
                bucket = self._scope_bucket(scope, create=False)
                if not bucket:
                    return {}
                pairs = bucket.get("must_link", [])
            else:
                pairs = self._data.get("must_link", [])

            parent = {}

            def find(x):
                parent.setdefault(x, x)
                if parent[x] != x:
                    parent[x] = find(parent[x])
                return parent[x]

            def union(a, b):
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra

            for key in pairs:
                parts = key.split("::", 1)
                if len(parts) == 2:
                    union(parts[0], parts[1])

            return {cid: find(cid) for cid in parent}

    def get_face_must_link_components(self, session_scope: str = "") -> dict:
        """Union-find over stable face signatures within the given session scope."""
        with self._lock:
            scope = self._normalize_scope(session_scope)
            if not scope:
                return {}
            pairs = self._data.get("face_must_link", {}).get(scope, [])
            if not pairs:
                return {}

            parent = {}

            def find(x):
                parent.setdefault(x, x)
                if parent[x] != x:
                    parent[x] = find(parent[x])
                return parent[x]

            def union(a, b):
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra

            for key in pairs:
                parts = key.split("::", 1)
                if len(parts) == 2:
                    union(parts[0], parts[1])

            return {sig: find(sig) for sig in parent}

    @staticmethod
    def build_cluster_centroids(scan_results, clustered_groups):
        face_by_id = {f["id"]: f for f in scan_results}
        centroids = {}
        meta = {}

        groups = (
            clustered_groups.values()
            if isinstance(clustered_groups, dict)
            else clustered_groups
        )
        for group in groups:
            cid = group["cluster_id"]
            embs = []
            sigs = set()
            for face in group.get("faces", []):
                sigs.add(FaceLearningStore.face_signature(face))
                raw = face_by_id.get(face["id"])
                if raw and "embedding" in raw:
                    embs.append(raw["embedding"])
            if not embs:
                continue
            X = np.array(embs, dtype=np.float64)
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            norms = np.where(norms > 0, norms, 1.0)
            X = X / norms
            mean = np.mean(X, axis=0)
            norm = np.linalg.norm(mean)
            if norm > 0:
                mean = mean / norm
            centroids[cid] = mean
            meta[cid] = {
                "person_name": group.get("person_name", cid),
                "face_count": len(group.get("faces", [])),
                "sample_crop": group["faces"][0].get("crop_image") if group.get("faces") else None,
                "sigs": sigs,
            }
        return centroids, meta

    def suggest_pairs(
        self,
        scan_results,
        clustered_groups,
        limit=8,
        session_scope: str = "",
        sim_min: float = SUGGEST_SIM_MIN,
        sim_max: float = SUGGEST_SIM_MAX,
    ):
        with self._lock:
            centroids, meta = self.build_cluster_centroids(scan_results, clustered_groups)
            cluster_ids = list(centroids.keys())
            if len(cluster_ids) < 2:
                return []

            suggestions = []
            for i in range(len(cluster_ids)):
                for j in range(i + 1, len(cluster_ids)):
                    ca, cb = cluster_ids[i], cluster_ids[j]
                    if ca == "person_unidentified" or cb == "person_unidentified":
                        continue
                    sigs_a = meta[ca]["sigs"]
                    sigs_b = meta[cb]["sigs"]
                    if self.is_cannot_link(
                        ca, cb, session_scope=session_scope, sigs_a=sigs_a, sigs_b=sigs_b
                    ):
                        continue
                    if self.is_must_link(
                        ca, cb, session_scope=session_scope, sigs_a=sigs_a, sigs_b=sigs_b
                    ):
                        continue
                    if self.is_dismissed(ca, cb, session_scope=session_scope):
                        continue

                    if centroids[ca].shape != centroids[cb].shape:
                        continue
                    sim = float(np.dot(centroids[ca], centroids[cb]))
                    if sim < sim_min or sim > sim_max:
                        continue

                    # Priority: borderline similarity + smaller groups (likely duplicate splits)
                    size_a = meta[ca]["face_count"]
                    size_b = meta[cb]["face_count"]
                    borderline = 1.0 - abs(sim - 0.56) / 0.20
                    priority = borderline * (1.0 + 2.0 / (size_a + size_b))

                    suggestions.append(
                        {
                            "cluster_a": ca,
                            "cluster_b": cb,
                            "similarity": round(sim, 4),
                            "cosine_distance": round(1.0 - sim, 4),
                            "priority": round(priority, 4),
                            "person_a": meta[ca]["person_name"],
                            "person_b": meta[cb]["person_name"],
                            "face_count_a": size_a,
                            "face_count_b": size_b,
                            "sample_crop_a": meta[ca]["sample_crop"],
                            "sample_crop_b": meta[cb]["sample_crop"],
                        }
                    )

            suggestions.sort(key=lambda x: x["priority"], reverse=True)
            return suggestions[:limit]

    def prototype_hints_for_clusters(self, scan_results, clustered_groups):
        """Match unnamed/small clusters to learned named prototypes of matching dimension."""
        with self._lock:
            centroids, meta = self.build_cluster_centroids(scan_results, clustered_groups)
            prototypes = self._data.get("person_prototypes", [])
            if not prototypes or not centroids:
                return []

            hints = []
            for cid, centroid in centroids.items():
                if cid == "person_unidentified":
                    continue
                name = meta[cid]["person_name"]
                if (
                    name
                    and not name.startswith("Nhóm người")
                    and not name.startswith("Người chưa")
                    and not name.startswith("Chưa xác định")
                ):
                    continue
                best_name = None
                best_sim = 0.0
                c_dim = centroid.shape[0]
                for proto in prototypes:
                    emb = proto.get("embedding", [])
                    if len(emb) != c_dim:
                        continue
                    pvec = np.array(emb, dtype=np.float64)
                    sim = float(np.dot(centroid, pvec))
                    if sim > best_sim:
                        best_sim = sim
                        best_name = proto["name"]
                if best_name and best_sim >= 0.55:
                    hints.append(
                        {
                            "cluster_id": cid,
                            "suggested_name": best_name,
                            "similarity": round(best_sim, 4),
                        }
                    )
            return hints

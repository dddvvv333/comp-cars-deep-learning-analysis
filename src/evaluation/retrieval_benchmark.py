"""Forensic Content-Based Image Retrieval (CBIR) & verification benchmark.

Strictly PyTorch-free (pure NumPy, SciPy, and scikit-learn) so Stage 2 CPU
pipelines and ``compcars-report`` remain lightweight.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from src.config.defaults import DEFAULT_SEED

__all__ = [
    "alpha_query_expansion",
    "evaluate_cross_view_retrieval",
    "evaluate_retrieval",
    "evaluate_verification_calibration",
    "k_reciprocal_rerank",
    "run_retrieval_benchmark",
]


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2-D float32 array without dividing by zero."""
    arr = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    out: np.ndarray = arr / safe
    return out


def alpha_query_expansion(
    embeddings: np.ndarray,
    *,
    alpha: float = 3.0,
    top_k: int = 5,
) -> np.ndarray:
    """Refine embeddings via alpha-weighted Query Expansion (alpha-QE)."""
    norm = _l2_normalize(embeddings)
    n_samples = int(norm.shape[0])
    if n_samples < 2:
        return norm
    k = max(1, min(int(top_k), n_samples))
    sim = norm @ norm.T
    top_idx = np.argsort(-sim, axis=1)[:, :k]
    expanded = np.empty_like(norm)
    for i in range(n_samples):
        nbrs = top_idx[i]
        weights = np.maximum(sim[i, nbrs], 0.0) ** float(alpha)
        weight_sum = float(np.sum(weights))
        if weight_sum <= 1e-12:
            expanded[i] = norm[i]
        else:
            expanded[i] = (weights[:, None] * norm[nbrs]).sum(axis=0) / weight_sum
    return _l2_normalize(expanded)


def k_reciprocal_rerank(
    query_embeddings: np.ndarray,
    gallery_embeddings: np.ndarray,
    *,
    k1: int = 20,
    k2: int = 6,
    lambda_value: float = 0.3,
) -> np.ndarray:
    """Zhong et al. (CVPR 2017) k-reciprocal re-ranking similarity matrix.

    Returns a ``[N_q, N_g]`` float32 refined similarity matrix (higher is better).
    """
    q_norm = _l2_normalize(query_embeddings)
    g_norm = _l2_normalize(gallery_embeddings)
    query_num = int(q_norm.shape[0])
    gallery_num = int(g_norm.shape[0])
    all_num = query_num + gallery_num

    if query_num == 0 or gallery_num == 0:
        return np.zeros((query_num, gallery_num), dtype=np.float32)

    k1_eff = max(1, min(int(k1), all_num - 1))
    k2_eff = max(1, min(int(k2), all_num - 1))

    all_feat = np.vstack([q_norm, g_norm])
    orig_dist = np.clip(2.0 - 2.0 * (all_feat @ all_feat.T), 0.0, None).astype(
        np.float32
    )
    max_d = float(np.max(orig_dist))
    if max_d > 1e-12:
        orig_dist = orig_dist / max_d

    initial_rank = np.argsort(orig_dist, axis=1)
    v_mat = np.zeros((all_num, all_num), dtype=np.float32)

    for i in range(all_num):
        forward_k = initial_rank[i, : k1_eff + 1]
        backward_k = initial_rank[forward_k, : k1_eff + 1]
        fi = np.where(backward_k == i)[0]
        k_recip = forward_k[fi]
        k_recip_exp = set(k_recip.tolist())

        for candidate in k_recip:
            c_k = max(1, int(round(k1_eff / 2.0)))
            cand_fwd = initial_rank[candidate, : c_k + 1]
            cand_bwd = initial_rank[cand_fwd, : c_k + 1]
            c_fi = np.where(cand_bwd == candidate)[0]
            cand_recip = cand_fwd[c_fi]
            if len(np.intersect1d(cand_recip, k_recip)) > (2.0 / 3.0) * len(
                cand_recip
            ):
                k_recip_exp.update(cand_recip.tolist())

        k_recip_arr = np.array(sorted(k_recip_exp), dtype=np.int64)
        weights = np.exp(-orig_dist[i, k_recip_arr])
        w_sum = float(np.sum(weights))
        if w_sum > 1e-12:
            v_mat[i, k_recip_arr] = weights / w_sum

    if k2_eff > 1:
        v_qe = np.zeros_like(v_mat)
        for i in range(all_num):
            v_qe[i] = np.mean(v_mat[initial_rank[i, :k2_eff]], axis=0)
        v_mat = v_qe

    # Compute Jaccard distance on query rows vs gallery columns
    jaccard_dist = np.zeros((query_num, gallery_num), dtype=np.float32)
    for i in range(query_num):
        temp_min = np.minimum(v_mat[i : i + 1], v_mat[query_num:])
        denom = 2.0 - np.sum(temp_min, axis=1)
        denom = np.where(denom > 1e-12, denom, 1.0)
        jaccard_dist[i] = 1.0 - np.sum(temp_min, axis=1) / denom

    qg_orig = orig_dist[:query_num, query_num:]
    final_dist = (1.0 - float(lambda_value)) * jaccard_dist + float(
        lambda_value
    ) * qg_orig
    refined: np.ndarray = (1.0 - final_dist).astype(np.float32)
    return refined


def evaluate_retrieval(
    query_embeddings: np.ndarray,
    query_labels: np.ndarray,
    *,
    gallery_embeddings: np.ndarray | None = None,
    gallery_labels: np.ndarray | None = None,
    query_camera_ids: np.ndarray | None = None,
    gallery_camera_ids: np.ndarray | None = None,
    k_values: Sequence[int] = (1, 5, 10, 20),
    use_alpha_qe: bool = False,
    alpha_qe_alpha: float = 3.0,
    alpha_qe_top_k: int = 5,
    use_rerank: bool = False,
    rerank_k1: int = 20,
    rerank_k2: int = 6,
    rerank_lambda: float = 0.3,
) -> dict[str, Any]:
    """Compute CBIR metrics: Recall@K, Precision@K, mAP, mAP@R, MRR, NDCG, CMC."""
    q_emb = _l2_normalize(query_embeddings)
    q_lbl = np.asarray(query_labels)
    is_loo = gallery_embeddings is None
    if is_loo:
        g_emb = q_emb
        g_lbl = q_lbl
        q_cam = (
            np.asarray(query_camera_ids) if query_camera_ids is not None else None
        )
        g_cam = q_cam
    else:
        assert gallery_embeddings is not None
        g_emb = _l2_normalize(gallery_embeddings)
        g_lbl = np.asarray(gallery_labels if gallery_labels is not None else q_lbl)
        q_cam = (
            np.asarray(query_camera_ids) if query_camera_ids is not None else None
        )
        g_cam = (
            np.asarray(gallery_camera_ids) if gallery_camera_ids is not None else None
        )

    if use_alpha_qe:
        if is_loo:
            q_emb = alpha_query_expansion(
                q_emb, alpha=alpha_qe_alpha, top_k=alpha_qe_top_k
            )
            g_emb = q_emb
        else:
            q_emb = alpha_query_expansion(
                q_emb, alpha=alpha_qe_alpha, top_k=alpha_qe_top_k
            )
            g_emb = alpha_query_expansion(
                g_emb, alpha=alpha_qe_alpha, top_k=alpha_qe_top_k
            )

    if use_rerank:
        sim_matrix = k_reciprocal_rerank(
            q_emb,
            g_emb,
            k1=rerank_k1,
            k2=rerank_k2,
            lambda_value=rerank_lambda,
        )
    else:
        sim_matrix = q_emb @ g_emb.T

    n_q = int(q_emb.shape[0])
    n_g = int(g_emb.shape[0])
    max_k = min(20, max(1, n_g - (1 if is_loo else 0)))

    recall_hits: dict[int, list[float]] = {int(k): [] for k in k_values}
    precision_vals: dict[int, list[float]] = {int(k): [] for k in k_values}
    ap_list: list[float] = []
    map_r_list: list[float] = []
    rr_list: list[float] = []
    ndcg5_list: list[float] = []
    ndcg10_list: list[float] = []
    cmc_sum = np.zeros(max_k, dtype=np.float64)

    for i in range(n_q):
        valid = np.ones(n_g, dtype=bool)
        if is_loo:
            valid[i] = False
        if q_cam is not None and g_cam is not None:
            same_id_cam = (g_lbl == q_lbl[i]) & (g_cam == q_cam[i])
            valid &= ~same_id_cam

        valid_idx = np.where(valid)[0]
        if len(valid_idx) == 0:
            continue
        scores = sim_matrix[i, valid_idx]
        order = np.argsort(-scores)
        ranked_labels = g_lbl[valid_idx[order]]
        matches = (ranked_labels == q_lbl[i]).astype(np.float64)
        n_pos = int(np.sum(matches))
        if n_pos == 0:
            continue

        # CMC & Recall@K / Precision@K
        cumsum = np.cumsum(matches)
        first_hit = int(np.argmax(matches))
        rr_list.append(1.0 / float(first_hit + 1))

        cmc_len = min(max_k, len(matches))
        if first_hit < cmc_len:
            cmc_sum[first_hit:] += 1.0

        for k in k_values:
            k_i = int(k)
            k_eff = min(k_i, len(matches))
            recall_hits[k_i].append(1.0 if matches[:k_eff].any() else 0.0)
            precision_vals[k_i].append(float(np.sum(matches[:k_eff]) / k_eff))

        # AP (mean average precision)
        pos_ranks = np.where(matches > 0)[0] + 1
        prec_at_pos = cumsum[pos_ranks - 1] / pos_ranks
        ap_list.append(float(np.mean(prec_at_pos)))

        # mAP@R (Musgrave et al. ECCV 2020)
        r = min(n_pos, len(matches))
        r_matches = matches[:r]
        r_prec = np.cumsum(r_matches) / np.arange(1, r + 1)
        map_r_list.append(float(np.sum(r_prec * r_matches) / max(1, n_pos)))

        # NDCG@5 and NDCG@10
        for cut, store in ((5, ndcg5_list), (10, ndcg10_list)):
            c_eff = min(cut, len(matches))
            discounts = 1.0 / np.log2(np.arange(2, c_eff + 2))
            dcg = float(np.sum(matches[:c_eff] * discounts))
            ideal_hits = min(n_pos, c_eff)
            idcg = float(np.sum(discounts[:ideal_hits]))
            store.append(dcg / idcg if idcg > 0 else 0.0)

    n_valid = len(ap_list)
    result: dict[str, Any] = {
        "mAP": float(np.mean(ap_list)) if n_valid else 0.0,
        "mAP@R": float(np.mean(map_r_list)) if n_valid else 0.0,
        "mrr": float(np.mean(rr_list)) if n_valid else 0.0,
        "ndcg@5": float(np.mean(ndcg5_list)) if n_valid else 0.0,
        "ndcg@10": float(np.mean(ndcg10_list)) if n_valid else 0.0,
        "cmc": (cmc_sum / n_valid).tolist() if n_valid else [0.0] * max_k,
        "num_queries": n_q,
        "num_valid_queries": n_valid,
    }
    for k in k_values:
        k_i = int(k)
        result[f"recall@{k_i}"] = (
            float(np.mean(recall_hits[k_i])) if recall_hits[k_i] else 0.0
        )
        result[f"precision@{k_i}"] = (
            float(np.mean(precision_vals[k_i])) if precision_vals[k_i] else 0.0
        )
    return result


def evaluate_cross_view_retrieval(
    front_embeddings: np.ndarray,
    front_labels: np.ndarray,
    rear_embeddings: np.ndarray,
    rear_labels: np.ndarray,
    **kwargs: Any,
) -> dict[str, Any]:
    """Evaluate bidirectional cross-view retrieval (front<->rear)."""
    f2r = evaluate_retrieval(
        front_embeddings,
        front_labels,
        gallery_embeddings=rear_embeddings,
        gallery_labels=rear_labels,
        **kwargs,
    )
    r2f = evaluate_retrieval(
        rear_embeddings,
        rear_labels,
        gallery_embeddings=front_embeddings,
        gallery_labels=front_labels,
        **kwargs,
    )
    return {
        "front_to_rear": f2r,
        "rear_to_front": r2f,
        "mean_mAP": float(0.5 * (f2r["mAP"] + r2f["mAP"])),
        "mean_recall@1": float(0.5 * (f2r["recall@1"] + r2f["recall@1"])),
    }


def evaluate_verification_calibration(
    embeddings: np.ndarray,
    labels: np.ndarray,
    *,
    max_pairs: int = 20000,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Compute pairwise verification ROC-AUC, EER, and TAR@FAR={0.01, 0.001}."""
    norm = _l2_normalize(embeddings)
    lbl = np.asarray(labels)
    n_samples = int(norm.shape[0])
    if n_samples < 3:
        return {
            "roc_auc": 0.0,
            "eer": 1.0,
            "eer_threshold": 0.0,
            "tar_at_far_0.01": 0.0,
            "threshold_at_far_0.01": 1.0,
            "tar_at_far_0.001": 0.0,
            "threshold_at_far_0.001": 1.0,
            "num_pairs": 0.0,
        }

    iu, ju = np.triu_indices(n_samples, k=1)
    n_pairs = len(iu)
    if n_pairs > max_pairs:
        rng = np.random.default_rng(seed)
        sel = rng.choice(n_pairs, size=max_pairs, replace=False)
        iu, ju = iu[sel], ju[sel]
        n_pairs = max_pairs

    y_true = (lbl[iu] == lbl[ju]).astype(np.int32)
    if len(np.unique(y_true)) < 2:
        return {
            "roc_auc": 0.0,
            "eer": 1.0,
            "eer_threshold": 0.0,
            "tar_at_far_0.01": 0.0,
            "threshold_at_far_0.01": 1.0,
            "tar_at_far_0.001": 0.0,
            "threshold_at_far_0.001": 1.0,
            "num_pairs": float(n_pairs),
        }

    y_scores = np.sum(norm[iu] * norm[ju], axis=1)
    auc = float(roc_auc_score(y_true, y_scores))
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    eer_idx = int(np.argmin(np.abs(fnr - fpr)))
    eer = float(0.5 * (fpr[eer_idx] + fnr[eer_idx]))
    eer_thr = float(thresholds[eer_idx])

    def _tar_at_far(target_far: float) -> tuple[float, float]:
        mask = fpr <= target_far
        if not np.any(mask):
            return 0.0, float(thresholds[0])
        idx = int(np.where(mask)[0][-1])
        return float(tpr[idx]), float(thresholds[idx])

    tar_01, thr_01 = _tar_at_far(0.01)
    tar_001, thr_001 = _tar_at_far(0.001)
    return {
        "roc_auc": auc,
        "eer": eer,
        "eer_threshold": eer_thr,
        "tar_at_far_0.01": tar_01,
        "threshold_at_far_0.01": thr_01,
        "tar_at_far_0.001": tar_001,
        "threshold_at_far_0.001": thr_001,
        "num_pairs": float(n_pairs),
    }


def run_retrieval_benchmark(
    embeddings: np.ndarray,
    labels: np.ndarray,
    *,
    camera_ids: np.ndarray | None = None,
    use_alpha_qe: bool = False,
    use_rerank: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run full retrieval + verification calibration benchmark."""
    retrieval = evaluate_retrieval(
        embeddings,
        labels,
        query_camera_ids=camera_ids,
        gallery_camera_ids=camera_ids,
        use_alpha_qe=use_alpha_qe,
        use_rerank=use_rerank,
    )
    verification = evaluate_verification_calibration(
        embeddings, labels, seed=seed
    )
    return {
        **retrieval,
        "verification": verification,
    }

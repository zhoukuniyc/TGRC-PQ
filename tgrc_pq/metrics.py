from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class RetrievalMetrics:
    r1_t2i: float
    r5_t2i: float
    r10_t2i: float
    avg_t2i: float
    r1_i2t: float
    r5_i2t: float
    r10_i2t: float
    avg_i2t: float
    avg_total: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _recall_at_k(
    query_feats: torch.Tensor,
    base_feats: torch.Tensor,
    query_ids: list[Any],
    base_ids: list[Any],
    ks: tuple[int, ...] = (1, 5, 10),
    chunk_size: int = 512,
    normalize: bool = True,
) -> dict[int, float]:
    if normalize:
        query_feats = F.normalize(query_feats, dim=-1)
        base_feats = F.normalize(base_feats, dim=-1)

    max_k = max(ks)
    hits = {k: 0 for k in ks}
    base_ids_arr = np.asarray(base_ids, dtype=object)

    for start in range(0, query_feats.shape[0], chunk_size):
        end = min(start + chunk_size, query_feats.shape[0])
        sims = query_feats[start:end] @ base_feats.T
        topk = sims.topk(max_k, dim=1).indices.detach().cpu().numpy()

        for row, query_id in zip(topk, query_ids[start:end]):
            retrieved = base_ids_arr[row]
            for k in ks:
                if np.any(retrieved[:k] == query_id):
                    hits[k] += 1

    total = len(query_ids)
    return {k: 100.0 * hits[k] / total for k in ks}


def evaluate_asymmetric_retrieval(
    text_feats: torch.Tensor,
    image_feats: torch.Tensor,
    text_feats_pq: torch.Tensor,
    image_feats_pq: torch.Tensor,
    iids: list[Any],
    tiids: list[Any],
    chunk_size: int = 512,
    normalize: bool = True,
) -> RetrievalMetrics:
    """Evaluate text->image and image->text with original query and quantized gallery."""

    uniq_ids, uniq_idx = np.unique(np.asarray(iids, dtype=object), return_index=True)
    uniq_idx = torch.as_tensor(uniq_idx, device=image_feats.device)
    image_feats_unique = image_feats.index_select(0, uniq_idx)
    image_feats_pq_unique = image_feats_pq.index_select(0, uniq_idx.to(image_feats_pq.device))
    uniq_ids_list = list(uniq_ids)

    t2i = _recall_at_k(
        query_feats=text_feats,
        base_feats=image_feats_pq_unique,
        query_ids=tiids,
        base_ids=uniq_ids_list,
        chunk_size=chunk_size,
        normalize=normalize,
    )
    i2t = _recall_at_k(
        query_feats=image_feats_unique,
        base_feats=text_feats_pq,
        query_ids=uniq_ids_list,
        base_ids=tiids,
        chunk_size=chunk_size,
        normalize=normalize,
    )

    avg_t2i = (t2i[1] + t2i[5] + t2i[10]) / 3.0
    avg_i2t = (i2t[1] + i2t[5] + i2t[10]) / 3.0
    return RetrievalMetrics(
        r1_t2i=t2i[1],
        r5_t2i=t2i[5],
        r10_t2i=t2i[10],
        avg_t2i=avg_t2i,
        r1_i2t=i2t[1],
        r5_i2t=i2t[5],
        r10_i2t=i2t[10],
        avg_i2t=avg_i2t,
        avg_total=(avg_t2i + avg_i2t) / 2.0,
    )

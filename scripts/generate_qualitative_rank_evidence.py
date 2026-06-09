from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import textwrap
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


TASK_DIRS = {
    "coco": "coco_retrieval",
    "f30k": "flickr30k",
    "flickr30k": "flickr30k",
    "open": "open",
    "openimages": "open",
}

INDEX_FILES = {
    "coco": ("coco", "coco_retrieval.{split}.jsonl"),
    "f30k": ("flickr30k", "flickr30k.{split}.jsonl"),
    "flickr30k": ("flickr30k", "flickr30k.{split}.jsonl"),
    "open": ("open", "open.{split}.jsonl"),
    "openimages": ("open", "open.{split}.jsonl"),
}

DATASET_IMAGE_DIRS = {
    "mscoco_val2017": "coco-images",
    "mscoco_train2017": "coco-images",
    "mscoco_test2017": "coco-images",
    "Flick30k": "flickr30k-images",
    "ADE20k": "ade20k-images",
    "open_image": "open_images-images",
    "open_images": "open_images-images",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate deterministic qualitative rank evidence from "
            "existing Faiss quantization and a trained residual calibrator."
        )
    )
    parser.add_argument("--data-root", default="data/lightcmr_bench")
    parser.add_argument("--task", default="coco", choices=sorted(TASK_DIRS))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--baseline-type", default="pq", choices=["pq", "opq", "rq"])
    parser.add_argument("--M", type=int, default=4)
    parser.add_argument("--Ks", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--pq-init-dir", default="faiss_models")
    parser.add_argument("--feature-cache-dir", default="runs/faiss_feature_cache")
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--retrieval-dim", type=int, default=64)
    parser.add_argument("--lift-hidden-dim", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--num-examples", type=int, default=8)
    parser.add_argument("--calibrated-hit-k", type=int, default=5)
    parser.add_argument("--baseline-miss-k", type=int, default=10)
    parser.add_argument("--max-caption-chars", type=int, default=220)
    parser.add_argument("--ln-index-root", default="datas/ln_Index")
    parser.add_argument("--ann-root", default="/home/ubuntu/WorkAI/Datasets/LocalizedNarratives/annotations")
    parser.add_argument("--img-root", default="/home/ubuntu/WorkAI/Datasets/LocalizedNarratives/images")
    parser.add_argument("--copy-images", action="store_true")
    parser.add_argument(
        "--output-dir",
        default="runs/locked_main_table/qualitative_rank_evidence",
    )
    return parser.parse_args()


def checkpoint_path(args: argparse.Namespace) -> Path:
    if args.checkpoint:
        return Path(args.checkpoint)
    task = canonical_task(args.task)
    run_dir = (
        Path("runs/locked_main_table/calibrated")
        / args.baseline_type
        / f"seed_{args.seed}"
        / f"{task}_{args.baseline_type}_M{args.M}_Ks{args.Ks}"
    )
    if args.baseline_type == "pq":
        name = f"{task}-M{args.M}-K{args.Ks}-decoder-calibrator-best.pth"
    else:
        name = f"{task}-{args.baseline_type}-M{args.M}-K{args.Ks}-decoder-calibrator-best.pth"
    return run_dir / "checkpoints" / name


def canonical_task(task: str) -> str:
    task = task.lower()
    if task in {"flickr30k", "f30k"}:
        return "f30k"
    if task in {"open", "openimages"}:
        return "open"
    return task


def load_ids(data_root: Path, task: str, split: str) -> list[dict[str, Any]]:
    task_dir = TASK_DIRS[task]
    path = data_root / "embeddings_mini_d64" / task_dir / split / "ids.json"
    with path.open("r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise ValueError(f"Expected a list in {path}")
    return records


def internal_image_id(record: dict[str, Any]) -> str:
    return str(record.get("image_id", record.get("id")))


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


@dataclass
class ImageInfo:
    internal_image_id: str
    real_dataset_id: str = ""
    real_image_id: str = ""
    image_path: str = ""
    image_exists: bool = False
    annotation_file: str = ""
    annotation_offset: str = ""
    resolution_status: str = "not_resolved"


class ImagePathResolver:
    def __init__(self, task: str, split: str, ln_index_root: Path, ann_root: Path, img_root: Path):
        self.task = task
        self.split = split
        self.ln_index_root = ln_index_root
        self.ann_root = ann_root
        self.img_root = img_root
        folder, filename = INDEX_FILES[task]
        self.index_path = ln_index_root / folder / filename.format(split=split)
        self.by_image_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._ann_cache: dict[tuple[str, str], dict[str, Any] | None] = {}
        self.status = "ready"
        self._load_index()

    def _load_index(self) -> None:
        if not self.index_path.exists():
            self.status = f"missing_index:{self.index_path}"
            return
        with self.index_path.open("r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                self.by_image_id[str(item["image_id"])].append(item)

    def annotation_from_index_item(self, item: dict[str, Any]) -> dict[str, Any] | None:
        ann_file = str(item.get("annotation_file", ""))
        offset = str(item.get("offset", ""))
        key = (ann_file, offset)
        if key in self._ann_cache:
            return self._ann_cache[key]

        ann_path = Path(ann_file)
        if not ann_path.is_absolute():
            ann_path = self.ann_root / ann_path
        if not ann_path.exists():
            self._ann_cache[key] = None
            return None

        with ann_path.open("r", encoding="utf-8") as f:
            f.seek(int(offset))
            ann = json.loads(f.readline())
        self._ann_cache[key] = ann
        return ann

    def image_path_from_annotation(self, ann: dict[str, Any]) -> tuple[Path, str]:
        dataset_id = str(ann.get("dataset_id", ""))
        folder = DATASET_IMAGE_DIRS.get(dataset_id)
        if not folder:
            return Path(""), f"unknown_dataset_id:{dataset_id}"

        real_image_id = str(ann.get("image_id", ""))
        filename = real_image_id if Path(real_image_id).suffix else f"{real_image_id}.jpg"
        image_path = self.img_root / folder / filename
        if image_path.exists():
            return image_path, "resolved"

        stem = Path(filename).stem
        for suffix in [".jpg", ".jpeg", ".png"]:
            alt = self.img_root / folder / f"{stem}{suffix}"
            if alt.exists():
                return alt, "resolved_alt_suffix"
        return image_path, "resolved_missing_image_file"

    def resolve(self, record: dict[str, Any]) -> ImageInfo:
        iid = internal_image_id(record)
        info = ImageInfo(internal_image_id=iid)
        if self.status != "ready":
            info.resolution_status = self.status
            return info

        items = self.by_image_id.get(iid, [])
        if not items:
            info.resolution_status = "missing_internal_image_id"
            return info

        target_caption = record.get("caption")
        fallback: tuple[dict[str, Any], dict[str, Any]] | None = None
        for item in items:
            ann = self.annotation_from_index_item(item)
            if ann is None:
                continue
            if fallback is None:
                fallback = (item, ann)
            if target_caption and ann.get("caption") != target_caption:
                continue
            return self._info_from_item_ann(iid, item, ann, "resolved")

        if fallback is not None:
            item, ann = fallback
            return self._info_from_item_ann(iid, item, ann, "caption_fallback")

        info.resolution_status = "missing_annotation"
        return info

    def _info_from_item_ann(self, iid: str, item: dict[str, Any], ann: dict[str, Any], base_status: str) -> ImageInfo:
        image_path, path_status = self.image_path_from_annotation(ann)
        status = base_status if path_status == "resolved" else f"{base_status}:{path_status}"
        return ImageInfo(
            internal_image_id=iid,
            real_dataset_id=str(ann.get("dataset_id", "")),
            real_image_id=str(ann.get("image_id", "")),
            image_path=str(image_path) if image_path else "",
            image_exists=bool(image_path and image_path.exists()),
            annotation_file=str(item.get("annotation_file", "")),
            annotation_offset=str(item.get("offset", "")),
            resolution_status=status,
        )


def normalize_np(array: Any) -> Any:
    import numpy as np

    denom = np.linalg.norm(array, axis=1, keepdims=True)
    denom = np.maximum(denom, 1e-12)
    return array / denom


def compute_t2i_ranks(query_feats: Any, gallery_feats: Any, target_indices: Any, topk: int, chunk_size: int) -> tuple[Any, list[list[int]]]:
    import numpy as np

    query_feats = normalize_np(query_feats.astype("float32", copy=False))
    gallery_feats = normalize_np(gallery_feats.astype("float32", copy=False))
    ranks = np.empty(query_feats.shape[0], dtype=np.int64)
    topk_indices: list[list[int]] = []

    for start in range(0, query_feats.shape[0], chunk_size):
        end = min(start + chunk_size, query_feats.shape[0])
        sims = query_feats[start:end] @ gallery_feats.T
        target = target_indices[start:end]
        target_scores = sims[np.arange(end - start), target]
        ranks[start:end] = 1 + np.sum(sims > target_scores[:, None], axis=1)

        k = min(topk, gallery_feats.shape[0])
        if k == gallery_feats.shape[0]:
            part = np.argsort(-sims, axis=1)[:, :k]
        else:
            part = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
            row_scores = np.take_along_axis(sims, part, axis=1)
            order = np.argsort(-row_scores, axis=1)
            part = np.take_along_axis(part, order, axis=1)
        topk_indices.extend(part.astype(int).tolist())

    return ranks, topk_indices


def compute_i2t_ranks(
    query_feats: Any,
    gallery_feats: Any,
    query_ids: list[str],
    gallery_ids: list[str],
    topk: int,
    chunk_size: int,
) -> tuple[Any, list[list[int]]]:
    import numpy as np

    query_feats = normalize_np(query_feats.astype("float32", copy=False))
    gallery_feats = normalize_np(gallery_feats.astype("float32", copy=False))
    query_ids_arr = np.asarray(query_ids, dtype=object)
    gallery_ids_arr = np.asarray(gallery_ids, dtype=object)
    ranks = np.empty(query_feats.shape[0], dtype=np.int64)
    topk_indices: list[list[int]] = []

    for start in range(0, query_feats.shape[0], chunk_size):
        end = min(start + chunk_size, query_feats.shape[0])
        sims = query_feats[start:end] @ gallery_feats.T
        for local_idx, query_id in enumerate(query_ids_arr[start:end]):
            positive = gallery_ids_arr == query_id
            if not np.any(positive):
                ranks[start + local_idx] = gallery_feats.shape[0] + 1
                continue
            best_positive = np.max(sims[local_idx, positive])
            ranks[start + local_idx] = 1 + np.sum(sims[local_idx] > best_positive)

        k = min(topk, gallery_feats.shape[0])
        if k == gallery_feats.shape[0]:
            part = np.argsort(-sims, axis=1)[:, :k]
        else:
            part = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
            row_scores = np.take_along_axis(sims, part, axis=1)
            order = np.argsort(-row_scores, axis=1)
            part = np.take_along_axis(part, order, axis=1)
        topk_indices.extend(part.astype(int).tolist())

    return ranks, topk_indices


def tensor_to_numpy(tensor: Any) -> Any:
    return tensor.detach().cpu().numpy()


def build_features(args: argparse.Namespace, ckpt_path: Path):
    import torch
    from tgrc_pq.data import CrossModalDistillDataset, get_dataset_paths
    from scripts.train_decoder_calibrator import CrossModalCalibrator, quantize_dataset_faiss

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    student_dir, teacher_dir = get_dataset_paths(args.data_root, args.task)
    ds = CrossModalDistillDataset(student_dir, teacher_dir, args.split)
    data = quantize_dataset_faiss(
        ds=ds,
        task=canonical_task(args.task),
        baseline_type=args.baseline_type,
        model_root=args.pq_init_dir,
        cache_root=args.feature_cache_dir,
        m=args.M,
        ks=args.Ks,
    )

    calib = CrossModalCalibrator(
        64,
        args.hidden_dim,
        False,
        args.retrieval_dim,
        args.lift_hidden_dim,
    ).to(device)
    calib.load_state_dict(torch.load(ckpt_path, map_location=device))
    calib.eval()

    image_feats = data["image_feats"]
    text_feats = data["text_feats"]
    image_pq = data["image_pq"]
    text_pq = data["text_pq"]
    iids = [str(item) for item in data["iids"]]

    import numpy as np

    uniq_ids, uniq_idx_np = np.unique(np.asarray(iids, dtype=object), return_index=True)
    uniq_idx = torch.as_tensor(uniq_idx_np, dtype=torch.long)

    with torch.no_grad():
        image_pq_device = image_pq.to(device)
        text_pq_device = text_pq.to(device)
        image_feats_device = image_feats.to(device)
        text_feats_device = text_feats.to(device)
        image_gallery = calib.image_gallery_head(calib.image_decoder(image_pq_device)).cpu()
        text_gallery = calib.text_gallery_head(calib.text_decoder(text_pq_device)).cpu()
        image_query = calib.image_query_head(calib.image_query(image_feats_device)).cpu()
        text_query = calib.text_query_head(calib.text_query(text_feats_device)).cpu()

    return {
        "records": ds.ids,
        "iids": iids,
        "tiids": [str(item) for item in data["tiids"]],
        "gallery_ids": [str(item) for item in uniq_ids.tolist()],
        "uniq_idx": uniq_idx_np.tolist(),
        "baseline_text_query": tensor_to_numpy(text_feats),
        "baseline_image_gallery": tensor_to_numpy(image_pq.index_select(0, uniq_idx)),
        "baseline_image_query": tensor_to_numpy(image_feats.index_select(0, uniq_idx)),
        "baseline_text_gallery": tensor_to_numpy(text_pq),
        "calibrated_text_query": tensor_to_numpy(text_query),
        "calibrated_image_gallery": tensor_to_numpy(image_gallery.index_select(0, uniq_idx)),
        "calibrated_image_query": tensor_to_numpy(image_query.index_select(0, uniq_idx)),
        "calibrated_text_gallery": tensor_to_numpy(text_gallery),
    }


def make_rank_rows(args: argparse.Namespace, features: dict[str, Any]) -> tuple[list[dict[str, Any]], list[list[int]], list[list[int]]]:
    import numpy as np

    gallery_ids = features["gallery_ids"]
    id_to_gallery = {iid: idx for idx, iid in enumerate(gallery_ids)}
    target_indices = np.asarray([id_to_gallery[str(iid)] for iid in features["iids"]], dtype=np.int64)

    baseline_ranks, baseline_topk = compute_t2i_ranks(
        features["baseline_text_query"],
        features["baseline_image_gallery"],
        target_indices,
        args.topk,
        args.chunk_size,
    )
    calibrated_ranks, calibrated_topk = compute_t2i_ranks(
        features["calibrated_text_query"],
        features["calibrated_image_gallery"],
        target_indices,
        args.topk,
        args.chunk_size,
    )

    rows = []
    for idx, record in enumerate(features["records"]):
        b_rank = int(baseline_ranks[idx])
        c_rank = int(calibrated_ranks[idx])
        rows.append(
            {
                "task": canonical_task(args.task),
                "split": args.split,
                "baseline_type": args.baseline_type,
                "M": args.M,
                "Ks": args.Ks,
                "bits": args.M * 8,
                "seed": args.seed,
                "record_idx": idx,
                "internal_image_id": str(features["iids"][idx]),
                "caption": record.get("caption", ""),
                "baseline_rank_t2i": b_rank,
                "calibrated_rank_t2i": c_rank,
                "rank_improvement": b_rank - c_rank,
                "baseline_hit1": int(b_rank <= 1),
                "baseline_hit5": int(b_rank <= 5),
                "baseline_hit10": int(b_rank <= 10),
                "calibrated_hit1": int(c_rank <= 1),
                "calibrated_hit5": int(c_rank <= 5),
                "calibrated_hit10": int(c_rank <= 10),
            }
        )
    return rows, baseline_topk, calibrated_topk


def make_i2t_rank_rows(args: argparse.Namespace, features: dict[str, Any]) -> tuple[list[dict[str, Any]], list[list[int]], list[list[int]]]:
    baseline_ranks, baseline_topk = compute_i2t_ranks(
        features["baseline_image_query"],
        features["baseline_text_gallery"],
        features["gallery_ids"],
        features["tiids"],
        args.topk,
        args.chunk_size,
    )
    calibrated_ranks, calibrated_topk = compute_i2t_ranks(
        features["calibrated_image_query"],
        features["calibrated_text_gallery"],
        features["gallery_ids"],
        features["tiids"],
        args.topk,
        args.chunk_size,
    )

    rows = []
    for query_idx, iid in enumerate(features["gallery_ids"]):
        record_idx = int(features["uniq_idx"][query_idx])
        record = features["records"][record_idx]
        b_rank = int(baseline_ranks[query_idx])
        c_rank = int(calibrated_ranks[query_idx])
        rows.append(
            {
                "task": canonical_task(args.task),
                "split": args.split,
                "baseline_type": args.baseline_type,
                "M": args.M,
                "Ks": args.Ks,
                "bits": args.M * 8,
                "seed": args.seed,
                "query_idx": query_idx,
                "record_idx": record_idx,
                "internal_image_id": str(iid),
                "representative_caption": record.get("caption", ""),
                "baseline_rank_i2t": b_rank,
                "calibrated_rank_i2t": c_rank,
                "rank_improvement": b_rank - c_rank,
                "baseline_hit1": int(b_rank <= 1),
                "baseline_hit5": int(b_rank <= 5),
                "baseline_hit10": int(b_rank <= 10),
                "calibrated_hit1": int(c_rank <= 1),
                "calibrated_hit5": int(c_rank <= 5),
                "calibrated_hit10": int(c_rank <= 10),
            }
        )
    return rows, baseline_topk, calibrated_topk


def rank_summary(rows: list[dict[str, Any]], direction: str = "t2i") -> dict[str, float]:
    n = max(1, len(rows))
    return {
        f"rows_{direction}": len(rows),
        f"baseline_r1_{direction}": 100.0 * sum(row["baseline_hit1"] for row in rows) / n,
        f"baseline_r5_{direction}": 100.0 * sum(row["baseline_hit5"] for row in rows) / n,
        f"baseline_r10_{direction}": 100.0 * sum(row["baseline_hit10"] for row in rows) / n,
        f"calibrated_r1_{direction}": 100.0 * sum(row["calibrated_hit1"] for row in rows) / n,
        f"calibrated_r5_{direction}": 100.0 * sum(row["calibrated_hit5"] for row in rows) / n,
        f"calibrated_r10_{direction}": 100.0 * sum(row["calibrated_hit10"] for row in rows) / n,
    }


def select_examples(args: argparse.Namespace, rows: list[dict[str, Any]], direction: str = "t2i") -> list[dict[str, Any]]:
    baseline_rank_key = f"baseline_rank_{direction}"
    calibrated_rank_key = f"calibrated_rank_{direction}"
    text_key = "caption" if direction == "t2i" else "representative_caption"
    primary = [
        row
        for row in rows
        if row[calibrated_rank_key] <= args.calibrated_hit_k
        and row[baseline_rank_key] > args.baseline_miss_k
    ]
    primary.sort(
        key=lambda row: (
            len(str(row[text_key])) > args.max_caption_chars,
            row[calibrated_rank_key],
            -row["rank_improvement"],
            row["record_idx"],
        )
    )

    selected = primary[: args.num_examples]
    if len(selected) < args.num_examples:
        used = {row["record_idx"] for row in selected}
        fallback = [
            row
            for row in rows
            if row["record_idx"] not in used and row[calibrated_rank_key] <= args.calibrated_hit_k
        ]
        fallback.sort(
            key=lambda row: (
                len(str(row[text_key])) > args.max_caption_chars,
                row[calibrated_rank_key],
                -row["rank_improvement"],
                row["record_idx"],
            )
        )
        selected.extend(fallback[: args.num_examples - len(selected)])
    return selected


def row_for_topk(
    resolver: ImagePathResolver,
    records_by_iid: dict[str, dict[str, Any]],
    gallery_ids: list[str],
    top_indices: list[int],
    gt_iid: str,
) -> list[dict[str, Any]]:
    items = []
    for rank, gallery_idx in enumerate(top_indices, start=1):
        iid = gallery_ids[gallery_idx]
        rec = records_by_iid.get(iid, {"image_id": iid})
        info = resolver.resolve(rec)
        item = asdict(info)
        item.update({"rank": rank, "is_ground_truth": iid == gt_iid})
        items.append(item)
    return items


def row_for_topk_captions(
    records: list[dict[str, Any]],
    text_ids: list[str],
    top_indices: list[int],
    gt_iid: str,
) -> list[dict[str, Any]]:
    items = []
    for rank, text_idx in enumerate(top_indices, start=1):
        record = records[text_idx]
        iid = str(text_ids[text_idx])
        items.append(
            {
                "rank": rank,
                "record_idx": int(text_idx),
                "internal_image_id": iid,
                "caption": record.get("caption", ""),
                "is_ground_truth": iid == gt_iid,
            }
        )
    return items


def maybe_copy(src: str, dst: Path) -> str:
    if not src:
        return ""
    path = Path(src)
    if not path.exists():
        return ""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dst)
    return str(dst)


def enrich_selected_examples(
    args: argparse.Namespace,
    out_dir: Path,
    features: dict[str, Any],
    selected: list[dict[str, Any]],
    baseline_topk: list[list[int]],
    calibrated_topk: list[list[int]],
    resolver: ImagePathResolver,
) -> list[dict[str, Any]]:
    records_by_iid: dict[str, dict[str, Any]] = {}
    for record in features["records"]:
        iid = internal_image_id(record)
        records_by_iid.setdefault(iid, record)

    enriched = []
    for ex_idx, row in enumerate(selected, start=1):
        record = features["records"][row["record_idx"]]
        gt_info = resolver.resolve(record)
        baseline_items = row_for_topk(
            resolver,
            records_by_iid,
            features["gallery_ids"],
            baseline_topk[row["record_idx"]],
            row["internal_image_id"],
        )
        calibrated_items = row_for_topk(
            resolver,
            records_by_iid,
            features["gallery_ids"],
            calibrated_topk[row["record_idx"]],
            row["internal_image_id"],
        )

        item = dict(row)
        item["example_id"] = ex_idx
        item["ground_truth"] = asdict(gt_info)
        item["baseline_topk"] = baseline_items
        item["calibrated_topk"] = calibrated_items
        item["baseline_top1_is_ground_truth"] = bool(baseline_items and baseline_items[0]["is_ground_truth"])
        item["calibrated_top1_is_ground_truth"] = bool(calibrated_items and calibrated_items[0]["is_ground_truth"])
        item["ground_truth_image_path"] = gt_info.image_path
        item["ground_truth_image_exists"] = gt_info.image_exists
        item["baseline_top1_image_path"] = baseline_items[0]["image_path"] if baseline_items else ""
        item["calibrated_top1_image_path"] = calibrated_items[0]["image_path"] if calibrated_items else ""

        if args.copy_images:
            image_dir = out_dir / "images"
            item["copied_ground_truth_image"] = maybe_copy(gt_info.image_path, image_dir / f"ex{ex_idx:02d}_ground_truth.jpg")
            if baseline_items:
                item["copied_baseline_top1_image"] = maybe_copy(
                    baseline_items[0]["image_path"],
                    image_dir / f"ex{ex_idx:02d}_baseline_top1.jpg",
                )
            if calibrated_items:
                item["copied_calibrated_top1_image"] = maybe_copy(
                    calibrated_items[0]["image_path"],
                    image_dir / f"ex{ex_idx:02d}_calibrated_top1.jpg",
                )

        enriched.append(item)
    return enriched


def enrich_selected_i2t_examples(
    args: argparse.Namespace,
    out_dir: Path,
    features: dict[str, Any],
    selected: list[dict[str, Any]],
    baseline_topk: list[list[int]],
    calibrated_topk: list[list[int]],
    resolver: ImagePathResolver,
) -> list[dict[str, Any]]:
    enriched = []
    for ex_idx, row in enumerate(selected, start=1):
        record = features["records"][row["record_idx"]]
        query_info = resolver.resolve(record)
        baseline_items = row_for_topk_captions(
            features["records"],
            features["tiids"],
            baseline_topk[row["query_idx"]],
            row["internal_image_id"],
        )
        calibrated_items = row_for_topk_captions(
            features["records"],
            features["tiids"],
            calibrated_topk[row["query_idx"]],
            row["internal_image_id"],
        )

        item = dict(row)
        item["example_id"] = ex_idx
        item["query_image"] = asdict(query_info)
        item["baseline_topk_captions"] = baseline_items
        item["calibrated_topk_captions"] = calibrated_items
        item["baseline_top1_is_ground_truth"] = bool(baseline_items and baseline_items[0]["is_ground_truth"])
        item["calibrated_top1_is_ground_truth"] = bool(calibrated_items and calibrated_items[0]["is_ground_truth"])
        item["query_image_path"] = query_info.image_path
        item["query_image_exists"] = query_info.image_exists
        item["baseline_top1_caption"] = baseline_items[0]["caption"] if baseline_items else ""
        item["calibrated_top1_caption"] = calibrated_items[0]["caption"] if calibrated_items else ""

        if args.copy_images:
            image_dir = out_dir / "images"
            item["copied_query_image"] = maybe_copy(query_info.image_path, image_dir / f"i2t_ex{ex_idx:02d}_query.jpg")

        enriched.append(item)
    return enriched


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def flatten_selected_for_csv(examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in examples:
        rows.append(
            {
                "example_id": item["example_id"],
                "record_idx": item["record_idx"],
                "internal_image_id": item["internal_image_id"],
                "caption": item["caption"],
                "baseline_rank_t2i": item["baseline_rank_t2i"],
                "calibrated_rank_t2i": item["calibrated_rank_t2i"],
                "rank_improvement": item["rank_improvement"],
                "ground_truth_image_path": item["ground_truth_image_path"],
                "ground_truth_image_exists": item["ground_truth_image_exists"],
                "baseline_top1_image_path": item["baseline_top1_image_path"],
                "baseline_top1_is_ground_truth": item["baseline_top1_is_ground_truth"],
                "calibrated_top1_image_path": item["calibrated_top1_image_path"],
                "calibrated_top1_is_ground_truth": item["calibrated_top1_is_ground_truth"],
                "ground_truth": json_dumps(item["ground_truth"]),
                "baseline_topk": json_dumps(item["baseline_topk"]),
                "calibrated_topk": json_dumps(item["calibrated_topk"]),
            }
        )
    return rows


def flatten_selected_i2t_for_csv(examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in examples:
        rows.append(
            {
                "example_id": item["example_id"],
                "query_idx": item["query_idx"],
                "record_idx": item["record_idx"],
                "internal_image_id": item["internal_image_id"],
                "representative_caption": item["representative_caption"],
                "baseline_rank_i2t": item["baseline_rank_i2t"],
                "calibrated_rank_i2t": item["calibrated_rank_i2t"],
                "rank_improvement": item["rank_improvement"],
                "query_image_path": item["query_image_path"],
                "query_image_exists": item["query_image_exists"],
                "baseline_top1_caption": item["baseline_top1_caption"],
                "baseline_top1_is_ground_truth": item["baseline_top1_is_ground_truth"],
                "calibrated_top1_caption": item["calibrated_top1_caption"],
                "calibrated_top1_is_ground_truth": item["calibrated_top1_is_ground_truth"],
                "query_image": json_dumps(item["query_image"]),
                "baseline_topk_captions": json_dumps(item["baseline_topk_captions"]),
                "calibrated_topk_captions": json_dumps(item["calibrated_topk_captions"]),
            }
        )
    return rows


def truncate_caption(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def write_markdown(path: Path, args: argparse.Namespace, summary: dict[str, Any], examples: list[dict[str, Any]]) -> None:
    def image_link(copied_path: str) -> str:
        if not copied_path:
            return ""
        copied = Path(copied_path)
        try:
            copied = copied.relative_to(path.parent)
        except ValueError:
            pass
        return f"![]({copied.as_posix()})"

    lines = [
        "# Qualitative Rank Evidence",
        "",
        f"- task: `{canonical_task(args.task)}`",
        f"- split: `{args.split}`",
        f"- backbone: `{args.baseline_type.upper()}`",
        f"- setting: `M={args.M}, Ks={args.Ks}, seed={args.seed}`",
        f"- baseline T2I R@1/R@5/R@10: {summary['baseline_r1_t2i']:.2f} / {summary['baseline_r5_t2i']:.2f} / {summary['baseline_r10_t2i']:.2f}",
        f"- calibrated T2I R@1/R@5/R@10: {summary['calibrated_r1_t2i']:.2f} / {summary['calibrated_r5_t2i']:.2f} / {summary['calibrated_r10_t2i']:.2f}",
        "",
        "| Ex. | Query caption | PQ rank of matched image | TGRC-PQ rank of matched image | Ground-truth image path |",
        "|---:|---|---:|---:|---|",
    ]
    for item in examples:
        caption = truncate_caption(item["caption"], args.max_caption_chars).replace("|", "\\|")
        lines.append(
            "| {ex} | {caption} | {br} | {cr} | `{path}` |".format(
                ex=item["example_id"],
                caption=caption,
                br=item["baseline_rank_t2i"],
                cr=item["calibrated_rank_t2i"],
                path=item["ground_truth_image_path"],
            )
        )

    if any(item.get("copied_ground_truth_image") for item in examples):
        lines.extend(
            [
                "",
                "## Figure Panel Draft",
                "",
                "| Ex. | PQ top-1 | Matched image | TGRC-PQ top-1 |",
                "|---:|---|---|---|",
            ]
        )
        for item in examples:
            lines.append(
                "| {ex} | {base} | {gt} | {cal} |".format(
                    ex=item["example_id"],
                    base=image_link(item.get("copied_baseline_top1_image", "")),
                    gt=image_link(item.get("copied_ground_truth_image", "")),
                    cal=image_link(item.get("copied_calibrated_top1_image", "")),
                )
            )
    lines.extend(
        [
            "",
            "Suggested figure-caption wording:",
            "",
            (
                "For each text query, we report the rank of the matched image under the "
                "Faiss-PQ baseline and under TGRC-PQ. The examples are selected by a "
                f"deterministic rule: TGRC-PQ retrieves the matched image within top-{args.calibrated_hit_k}, "
                f"while the Faiss-PQ baseline ranks it outside top-{args.baseline_miss_k}."
            ),
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_i2t_markdown(path: Path, args: argparse.Namespace, summary: dict[str, Any], examples: list[dict[str, Any]]) -> None:
    def image_link(copied_path: str) -> str:
        if not copied_path:
            return ""
        copied = Path(copied_path)
        try:
            copied = copied.relative_to(path.parent)
        except ValueError:
            pass
        return f"![]({copied.as_posix()})"

    lines = [
        "# Image-to-Text Qualitative Rank Evidence",
        "",
        f"- task: `{canonical_task(args.task)}`",
        f"- split: `{args.split}`",
        f"- backbone: `{args.baseline_type.upper()}`",
        f"- setting: `M={args.M}, Ks={args.Ks}, seed={args.seed}`",
        f"- baseline I2T R@1/R@5/R@10: {summary['baseline_r1_i2t']:.2f} / {summary['baseline_r5_i2t']:.2f} / {summary['baseline_r10_i2t']:.2f}",
        f"- calibrated I2T R@1/R@5/R@10: {summary['calibrated_r1_i2t']:.2f} / {summary['calibrated_r5_i2t']:.2f} / {summary['calibrated_r10_i2t']:.2f}",
        "",
        "| Ex. | Query image path | PQ rank of a matched caption | TGRC-PQ rank of a matched caption | Representative ground-truth caption |",
        "|---:|---|---:|---:|---|",
    ]
    for item in examples:
        caption = truncate_caption(item["representative_caption"], args.max_caption_chars).replace("|", "\\|")
        lines.append(
            "| {ex} | `{path}` | {br} | {cr} | {caption} |".format(
                ex=item["example_id"],
                path=item["query_image_path"],
                br=item["baseline_rank_i2t"],
                cr=item["calibrated_rank_i2t"],
                caption=caption,
            )
        )

    lines.extend(["", "## Retrieved Caption Panel", ""])
    for item in examples:
        lines.extend(
            [
                f"### Example {item['example_id']}",
                "",
                image_link(item.get("copied_query_image", "")) or f"`{item['query_image_path']}`",
                "",
                f"- PQ top-1 caption: {truncate_caption(item['baseline_top1_caption'], args.max_caption_chars)}",
                f"- TGRC-PQ top-1 caption: {truncate_caption(item['calibrated_top1_caption'], args.max_caption_chars)}",
                f"- PQ rank of a matched caption: {item['baseline_rank_i2t']}",
                f"- TGRC-PQ rank of a matched caption: {item['calibrated_rank_i2t']}",
                "",
            ]
        )

    lines.extend(
        [
            "Suggested figure-caption wording:",
            "",
            (
                "For each image query, we report the rank of the first matched caption "
                "under the Faiss-PQ baseline and under TGRC-PQ. A caption is treated as "
                "matched when it shares the same image identifier as the query image."
            ),
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def make_contact_sheet(out_dir: Path, examples: list[dict[str, Any]]) -> str:
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageOps
    except ImportError:
        return ""

    panels = [
        ("copied_baseline_top1_image", "PQ top-1"),
        ("copied_ground_truth_image", "Matched image"),
        ("copied_calibrated_top1_image", "TGRC-PQ top-1"),
    ]
    cell_w = 280
    image_h = 190
    text_h = 44
    gutter = 12
    rows = len(examples)
    cols = len(panels)
    width = cols * cell_w + (cols + 1) * gutter
    height = rows * (image_h + text_h + gutter) + gutter

    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for row_idx, example in enumerate(examples):
        y0 = gutter + row_idx * (image_h + text_h + gutter)
        for col_idx, (key, label) in enumerate(panels):
            x0 = gutter + col_idx * (cell_w + gutter)
            copied = example.get(key, "")
            title = f"Ex {example['example_id']} | {label}"
            draw.text((x0, y0), title, fill=(0, 0, 0), font=font)
            image_box = (x0, y0 + text_h, x0 + cell_w, y0 + text_h + image_h)
            draw.rectangle(image_box, outline=(210, 210, 210), width=1)
            if not copied or not Path(copied).exists():
                draw.text((x0 + 8, y0 + text_h + 8), "missing image", fill=(120, 0, 0), font=font)
                continue
            with Image.open(copied) as img:
                img = img.convert("RGB")
                img = ImageOps.contain(img, (cell_w - 8, image_h - 8))
                px = x0 + (cell_w - img.width) // 2
                py = y0 + text_h + (image_h - img.height) // 2
                sheet.paste(img, (px, py))

    path = out_dir / "t2i_contact_sheet.jpg"
    sheet.save(path, quality=95)
    return str(path)


def make_i2t_contact_sheet(out_dir: Path, examples: list[dict[str, Any]], max_caption_chars: int) -> str:
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageOps
    except ImportError:
        return ""

    def wrapped_lines(draw: Any, text: str, font: Any, width: int, max_lines: int) -> list[str]:
        text = truncate_caption(text, max_caption_chars)
        lines: list[str] = []
        for paragraph in text.splitlines() or [""]:
            current = ""
            for word in paragraph.split():
                candidate = word if not current else f"{current} {word}"
                if draw.textlength(candidate, font=font) <= width:
                    current = candidate
                    continue
                if current:
                    lines.append(current)
                current = word
            if current:
                lines.append(current)
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            lines[-1] = textwrap.shorten(lines[-1], width=max(8, len(lines[-1]) - 3), placeholder="...")
        return lines

    image_w = 260
    image_h = 180
    caption_w = 420
    row_h = 238
    gutter = 14
    width = image_w + 2 * caption_w + 4 * gutter
    height = len(examples) * row_h + gutter

    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    title_font = ImageFont.load_default()

    for row_idx, example in enumerate(examples):
        y0 = gutter + row_idx * row_h
        image_x = gutter
        pq_x = image_x + image_w + gutter
        calib_x = pq_x + caption_w + gutter

        draw.text((image_x, y0), f"Ex {example['example_id']} | query image", fill=(0, 0, 0), font=title_font)
        image_box = (image_x, y0 + 24, image_x + image_w, y0 + 24 + image_h)
        draw.rectangle(image_box, outline=(210, 210, 210), width=1)
        copied = example.get("copied_query_image", "")
        if copied and Path(copied).exists():
            with Image.open(copied) as img:
                img = img.convert("RGB")
                img = ImageOps.contain(img, (image_w - 8, image_h - 8))
                px = image_x + (image_w - img.width) // 2
                py = y0 + 24 + (image_h - img.height) // 2
                sheet.paste(img, (px, py))
        else:
            draw.text((image_x + 8, y0 + 32), "missing image", fill=(120, 0, 0), font=font)

        panels = [
            (
                pq_x,
                "PQ top-1 caption",
                example["baseline_top1_caption"],
                example["baseline_rank_i2t"],
                example["baseline_top1_is_ground_truth"],
            ),
            (
                calib_x,
                "TGRC-PQ top-1 caption",
                example["calibrated_top1_caption"],
                example["calibrated_rank_i2t"],
                example["calibrated_top1_is_ground_truth"],
            ),
        ]
        for x0, label, caption, rank, is_gt in panels:
            draw.rectangle((x0, y0 + 24, x0 + caption_w, y0 + 24 + image_h), outline=(210, 210, 210), width=1)
            status = "matched" if is_gt else "not matched"
            draw.text((x0, y0), f"{label} | rank {rank} | {status}", fill=(0, 0, 0), font=title_font)
            y_text = y0 + 34
            for line in wrapped_lines(draw, caption, font, caption_w - 20, 8):
                draw.text((x0 + 10, y_text), line, fill=(30, 30, 30), font=font)
                y_text += 18

    path = out_dir / "i2t_contact_sheet.jpg"
    sheet.save(path, quality=95)
    return str(path)


def main() -> None:
    args = parse_args()
    args.task = canonical_task(args.task)
    ckpt_path = checkpoint_path(args)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    out_dir = (
        Path(args.output_dir)
        / f"{args.task}_{args.baseline_type}_M{args.M}_Ks{args.Ks}_seed{args.seed}_{args.split}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    features = build_features(args, ckpt_path)
    rows, baseline_topk, calibrated_topk = make_rank_rows(args, features)
    summary = rank_summary(rows, "t2i")
    selected = select_examples(args, rows, "t2i")
    i2t_rows, i2t_baseline_topk, i2t_calibrated_topk = make_i2t_rank_rows(args, features)
    i2t_summary = rank_summary(i2t_rows, "i2t")
    i2t_selected = select_examples(args, i2t_rows, "i2t")
    resolver = ImagePathResolver(
        args.task,
        args.split,
        Path(args.ln_index_root),
        Path(args.ann_root),
        Path(args.img_root),
    )
    enriched = enrich_selected_examples(
        args,
        out_dir,
        features,
        selected,
        baseline_topk,
        calibrated_topk,
        resolver,
    )
    enriched_i2t = enrich_selected_i2t_examples(
        args,
        out_dir,
        features,
        i2t_selected,
        i2t_baseline_topk,
        i2t_calibrated_topk,
        resolver,
    )

    full_rows = []
    for row in rows:
        full_rows.append(
            {
                **row,
                "baseline_topk_gallery_indices": json_dumps(baseline_topk[row["record_idx"]]),
                "calibrated_topk_gallery_indices": json_dumps(calibrated_topk[row["record_idx"]]),
            }
        )
    i2t_full_rows = []
    for row in i2t_rows:
        i2t_full_rows.append(
            {
                **row,
                "baseline_topk_text_indices": json_dumps(i2t_baseline_topk[row["query_idx"]]),
                "calibrated_topk_text_indices": json_dumps(i2t_calibrated_topk[row["query_idx"]]),
            }
        )

    write_csv(out_dir / "t2i_full_ranks.csv", full_rows)
    write_json(out_dir / "t2i_full_ranks.json", full_rows)
    write_csv(out_dir / "t2i_selected_examples.csv", flatten_selected_for_csv(enriched))
    write_json(out_dir / "t2i_selected_examples.json", enriched)
    write_markdown(out_dir / "t2i_examples.md", args, summary, enriched)
    contact_sheet = make_contact_sheet(out_dir, enriched) if args.copy_images else ""
    write_csv(out_dir / "i2t_full_ranks.csv", i2t_full_rows)
    write_json(out_dir / "i2t_full_ranks.json", i2t_full_rows)
    write_csv(out_dir / "i2t_selected_examples.csv", flatten_selected_i2t_for_csv(enriched_i2t))
    write_json(out_dir / "i2t_selected_examples.json", enriched_i2t)
    write_i2t_markdown(out_dir / "i2t_examples.md", args, i2t_summary, enriched_i2t)
    i2t_contact_sheet = make_i2t_contact_sheet(out_dir, enriched_i2t, args.max_caption_chars) if args.copy_images else ""

    manifest = {
        "output_dir": str(out_dir),
        "checkpoint": str(ckpt_path),
        "task": args.task,
        "split": args.split,
        "baseline_type": args.baseline_type,
        "M": args.M,
        "Ks": args.Ks,
        "seed": args.seed,
        "topk": args.topk,
        "num_examples_requested": args.num_examples,
        "num_t2i_examples_selected": len(enriched),
        "num_i2t_examples_selected": len(enriched_i2t),
        "selection_rule": {
            "calibrated_rank_t2i_lte": args.calibrated_hit_k,
            "baseline_rank_t2i_gt": args.baseline_miss_k,
            "calibrated_rank_i2t_lte": args.calibrated_hit_k,
            "baseline_rank_i2t_gt": args.baseline_miss_k,
        },
        "rank_summary": {**summary, **i2t_summary},
        "image_resolver_status": resolver.status,
        "index_path": str(resolver.index_path),
        "ann_root": str(args.ann_root),
        "img_root": str(args.img_root),
        "copied_images": bool(args.copy_images),
        "files": {
            "full_csv": str(out_dir / "t2i_full_ranks.csv"),
            "selected_csv": str(out_dir / "t2i_selected_examples.csv"),
            "selected_json": str(out_dir / "t2i_selected_examples.json"),
            "markdown": str(out_dir / "t2i_examples.md"),
            "contact_sheet": contact_sheet,
            "i2t_full_csv": str(out_dir / "i2t_full_ranks.csv"),
            "i2t_selected_csv": str(out_dir / "i2t_selected_examples.csv"),
            "i2t_selected_json": str(out_dir / "i2t_selected_examples.json"),
            "i2t_markdown": str(out_dir / "i2t_examples.md"),
            "i2t_contact_sheet": i2t_contact_sheet,
        },
    }
    write_json(out_dir / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

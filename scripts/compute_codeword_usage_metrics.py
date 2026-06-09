from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Iterable

import numpy as np

TASK_DIRS = {
    "coco": "coco_retrieval",
    "f30k": "flickr30k",
    "flickr30k": "flickr30k",
    "open": "open",
    "openimages": "open",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute codeword-usage metrics for saved Faiss quantizers.")
    parser.add_argument("--data-root", default="data/lightcmr_bench")
    parser.add_argument("--faiss-model-dir", default="faiss_models")
    parser.add_argument("--output-dir", default="runs/locked_main_table/summary")
    parser.add_argument("--tasks", nargs="+", default=["f30k", "coco", "open"])
    parser.add_argument("--baseline-types", nargs="+", choices=["pq", "opq", "rq"], default=["pq"])
    parser.add_argument("--ms", nargs="+", type=int, default=[2, 4, 8])
    parser.add_argument("--Ks", type=int, default=256)
    parser.add_argument("--splits", nargs="+", default=["test"], choices=["train", "val", "test"])
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if an OPQ/RQ index needs faiss but faiss is not importable.",
    )
    return parser.parse_args()


def try_import_faiss():
    try:
        import faiss  # type: ignore

        return faiss
    except Exception:
        return None


def try_import_torch():
    try:
        import torch  # type: ignore

        return torch
    except Exception:
        return None


def task_label(task: str) -> str:
    return {
        "f30k": "Flickr30K",
        "coco": "COCO",
        "open": "OpenImages",
    }.get(task, task)


def bits_for(m: int, ks: int) -> int:
    return int(m * math.log2(ks))


def get_dataset_paths(data_root: str | Path, task: str) -> tuple[Path, Path]:
    task_key = task.lower()
    if task_key not in TASK_DIRS:
        raise ValueError(f"Unknown task '{task}'. Expected one of {sorted(TASK_DIRS)}")
    root = Path(data_root)
    task_dir = TASK_DIRS[task_key]
    return root / "embeddings_mini_d64" / task_dir, root / "embeddings_large_d1024" / task_dir


def load_features(data_root: str, task: str, split: str) -> dict[str, np.ndarray]:
    student_dir, _teacher_dir = get_dataset_paths(data_root, task)
    split_dir = student_dir / split
    return {
        "image": np.load(split_dir / "image.npy").astype("float32", copy=False),
        "text": np.load(split_dir / "text.npy").astype("float32", copy=False),
    }


def assign_pq_from_codebook(features: np.ndarray, codebooks: np.ndarray, chunk_size: int) -> np.ndarray:
    m, ks, dsub = codebooks.shape
    if features.shape[1] != m * dsub:
        raise ValueError(f"Feature dim {features.shape[1]} does not match codebooks {(m, ks, dsub)}")

    codes = np.empty((features.shape[0], m), dtype=np.int32)
    for subspace in range(m):
        sub_feats = features[:, subspace * dsub : (subspace + 1) * dsub]
        centroids = codebooks[subspace].astype("float32", copy=False)
        for start in range(0, sub_feats.shape[0], chunk_size):
            stop = min(start + chunk_size, sub_feats.shape[0])
            chunk = sub_feats[start:stop]
            # Squared Euclidean distance to each centroid. Chunking keeps OpenImages
            # memory use bounded even for M=2 where dsub is larger.
            distances = ((chunk[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
            codes[start:stop, subspace] = distances.argmin(axis=1)
    return codes


def assign_with_faiss_index(index_path: Path, features: np.ndarray, m: int, chunk_size: int, faiss) -> np.ndarray:
    index = faiss.read_index(str(index_path))
    all_codes: list[np.ndarray] = []
    for start in range(0, features.shape[0], chunk_size):
        stop = min(start + chunk_size, features.shape[0])
        encoded = index.sa_encode(features[start:stop])
        encoded = np.asarray(encoded)
        if encoded.ndim == 1:
            encoded = encoded.reshape(stop - start, -1)
        all_codes.append(encoded.astype(np.int32, copy=False))
    codes = np.concatenate(all_codes, axis=0)
    if codes.shape[1] != m:
        raise ValueError(
            f"Expected {m} code columns from {index_path}, got shape {codes.shape}. "
            "This script currently assumes 8-bit per subquantizer codes."
        )
    return codes


def load_pq_codebooks(model_dir: Path, task: str, m: int, ks: int) -> dict[str, np.ndarray]:
    torch = try_import_torch()
    if torch is None:
        raise RuntimeError("torch is required for PQ .pt fallback when faiss is unavailable")
    path = model_dir / task / f"faiss_pq_M{m}_Ks{ks}.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu")
    return {
        "image": payload["image_codebooks"].detach().cpu().numpy().astype("float32"),
        "text": payload["text_codebooks"].detach().cpu().numpy().astype("float32"),
    }


def load_index_path(model_dir: Path, task: str, baseline_type: str, modality: str, m: int, ks: int) -> Path:
    meta_path = model_dir / task / f"faiss_{baseline_type}_M{m}_Ks{ks}.json"
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
        key = f"{modality}_index_path"
        if key in meta and meta[key]:
            return Path(meta[key])
    return model_dir / task / f"faiss_{baseline_type}_{modality}_M{m}_Ks{ks}.index"


def assignment_codes(
    *,
    features: np.ndarray,
    baseline_type: str,
    model_dir: Path,
    task: str,
    modality: str,
    m: int,
    ks: int,
    chunk_size: int,
    faiss,
    strict: bool,
) -> np.ndarray | None:
    if baseline_type == "pq":
        index_path = load_index_path(model_dir, task, baseline_type, modality, m, ks)
        if faiss is not None and index_path.exists():
            return assign_with_faiss_index(index_path, features, m, chunk_size, faiss)
        codebooks = load_pq_codebooks(model_dir, task, m, ks)[modality]
        return assign_pq_from_codebook(features, codebooks, chunk_size)

    if faiss is None:
        message = f"faiss is required to encode {baseline_type.upper()} codes for {task}/{modality}/M{m}."
        if strict:
            raise RuntimeError(message)
        print(f"[SKIP] {message}", file=sys.stderr)
        return None

    index_path = load_index_path(model_dir, task, baseline_type, modality, m, ks)
    if not index_path.exists():
        raise FileNotFoundError(index_path)
    return assign_with_faiss_index(index_path, features, m, chunk_size, faiss)


def gini(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    total = values.sum()
    if total <= 0:
        return 0.0
    sorted_values = np.sort(values)
    n = sorted_values.size
    weights = 2 * np.arange(1, n + 1) - n - 1
    return float(np.dot(weights, sorted_values) / (n * total))


def usage_metrics(codes: np.ndarray, ks: int) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    for subspace in range(codes.shape[1]):
        counts = np.bincount(codes[:, subspace].astype(np.int64), minlength=ks)[:ks]
        total = int(counts.sum())
        active = int(np.count_nonzero(counts))
        if total > 0:
            probs = counts[counts > 0].astype(np.float64) / total
            entropy = float(-(probs * np.log(probs)).sum())
            max_prob = float(counts.max() / total)
        else:
            entropy = 0.0
            max_prob = 0.0
        rows.append(
            {
                "subspace": subspace,
                "samples": total,
                "active_codewords": active,
                "active_ratio": active / ks,
                "entropy": entropy,
                "normalized_entropy": entropy / math.log(ks) if ks > 1 else 0.0,
                "perplexity": math.exp(entropy),
                "gini": gini(counts),
                "max_prob": max_prob,
            }
        )
    return rows


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(detailed_rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in detailed_rows:
        key = (
            row["task"],
            row["dataset"],
            row["baseline_type"],
            row["split"],
            row["modality"],
            row["M"],
            row["Ks"],
            row["bits"],
        )
        groups.setdefault(key, []).append(row)

    summary_rows: list[dict] = []
    for key, rows in groups.items():
        task, dataset, baseline_type, split, modality, m, ks, bits = key
        summary_rows.append(
            {
                "task": task,
                "dataset": dataset,
                "baseline_type": baseline_type,
                "split": split,
                "modality": modality,
                "M": m,
                "Ks": ks,
                "bits": bits,
                "subspaces": len(rows),
                "samples": rows[0]["samples"] if rows else 0,
                "active_codewords_mean": mean(float(r["active_codewords"]) for r in rows),
                "active_ratio_mean": mean(float(r["active_ratio"]) for r in rows),
                "entropy_mean": mean(float(r["entropy"]) for r in rows),
                "normalized_entropy_mean": mean(float(r["normalized_entropy"]) for r in rows),
                "perplexity_mean": mean(float(r["perplexity"]) for r in rows),
                "gini_mean": mean(float(r["gini"]) for r in rows),
                "max_prob_mean": mean(float(r["max_prob"]) for r in rows),
            }
        )

    # Add image/text averaged rows for easier reported tables.
    pair_groups: dict[tuple, list[dict]] = {}
    for row in summary_rows:
        if row["modality"] not in {"image", "text"}:
            continue
        key = (
            row["task"],
            row["dataset"],
            row["baseline_type"],
            row["split"],
            row["M"],
            row["Ks"],
            row["bits"],
        )
        pair_groups.setdefault(key, []).append(row)
    for key, rows in pair_groups.items():
        if len(rows) != 2:
            continue
        task, dataset, baseline_type, split, m, ks, bits = key
        summary_rows.append(
            {
                "task": task,
                "dataset": dataset,
                "baseline_type": baseline_type,
                "split": split,
                "modality": "image_text_mean",
                "M": m,
                "Ks": ks,
                "bits": bits,
                "subspaces": rows[0]["subspaces"],
                "samples": rows[0]["samples"],
                "active_codewords_mean": mean(float(r["active_codewords_mean"]) for r in rows),
                "active_ratio_mean": mean(float(r["active_ratio_mean"]) for r in rows),
                "entropy_mean": mean(float(r["entropy_mean"]) for r in rows),
                "normalized_entropy_mean": mean(float(r["normalized_entropy_mean"]) for r in rows),
                "perplexity_mean": mean(float(r["perplexity_mean"]) for r in rows),
                "gini_mean": mean(float(r["gini_mean"]) for r in rows),
                "max_prob_mean": mean(float(r["max_prob_mean"]) for r in rows),
            }
        )
    return summary_rows


def main() -> None:
    args = parse_args()
    faiss = try_import_faiss()
    model_dir = Path(args.faiss_model_dir)
    detailed_rows: list[dict] = []
    skipped: list[dict] = []

    for task in args.tasks:
        for split in args.splits:
            features_by_modality = load_features(args.data_root, task, split)
            for baseline_type in args.baseline_types:
                for m in args.ms:
                    for modality, features in features_by_modality.items():
                        try:
                            codes = assignment_codes(
                                features=features,
                                baseline_type=baseline_type,
                                model_dir=model_dir,
                                task=task,
                                modality=modality,
                                m=m,
                                ks=args.Ks,
                                chunk_size=args.chunk_size,
                                faiss=faiss,
                                strict=args.strict,
                            )
                        except Exception as exc:
                            if args.strict:
                                raise
                            skipped.append(
                                {
                                    "task": task,
                                    "baseline_type": baseline_type,
                                    "split": split,
                                    "modality": modality,
                                    "M": m,
                                    "Ks": args.Ks,
                                    "reason": repr(exc),
                                }
                            )
                            print(f"[SKIP] {task}/{baseline_type}/{split}/{modality}/M{m}: {exc}", file=sys.stderr)
                            continue
                        if codes is None:
                            skipped.append(
                                {
                                    "task": task,
                                    "baseline_type": baseline_type,
                                    "split": split,
                                    "modality": modality,
                                    "M": m,
                                    "Ks": args.Ks,
                                    "reason": "assignment unavailable",
                                }
                            )
                            continue
                        for metric_row in usage_metrics(codes, args.Ks):
                            detailed_rows.append(
                                {
                                    "task": task,
                                    "dataset": task_label(task),
                                    "baseline_type": baseline_type,
                                    "split": split,
                                    "modality": modality,
                                    "M": m,
                                    "Ks": args.Ks,
                                    "bits": bits_for(m, args.Ks),
                                    **metric_row,
                                }
                            )

    summary_rows = summarize(detailed_rows)
    output_dir = Path(args.output_dir)
    write_csv(output_dir / "codeword_usage_detailed.csv", detailed_rows)
    write_csv(output_dir / "codeword_usage_summary.csv", summary_rows)
    (output_dir / "codeword_usage_detailed.json").write_text(
        json.dumps(detailed_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "codeword_usage_summary.json").write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    manifest = {
        "output_dir": str(output_dir),
        "detailed_rows": len(detailed_rows),
        "summary_rows": len(summary_rows),
        "skipped": skipped,
        "tasks": args.tasks,
        "baseline_types": args.baseline_types,
        "ms": args.ms,
        "Ks": args.Ks,
        "splits": args.splits,
        "faiss_available": faiss is not None,
    }
    (output_dir / "codeword_usage_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PQ baseline with Faiss (paper Table 2/3/4 style).")
    parser.add_argument("--data-root", default="data/lightcmr_bench")
    parser.add_argument("--task", choices=["f30k", "flickr30k", "coco", "open", "openimages"], required=True)
    parser.add_argument("--M", type=int, required=True, help="Number of subspaces")
    parser.add_argument("--Ks", type=int, default=256, help="Codebook size per subspace")
    parser.add_argument(
        "--index-type",
        choices=["pq", "opq", "rq"],
        default="pq",
        help="Faiss quantization baseline to run: vanilla PQ, OPQ+PQ, or Residual Quantizer.",
    )
    parser.add_argument("--output-dir", default="runs/faiss_baseline")
    parser.add_argument("--train-limit", type=int, default=None, help="Optional train subset size for PQ codebook training")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--use-gpu-faiss", action="store_true")
    parser.add_argument("--faiss-gpu-id", type=int, default=0)
    parser.add_argument(
        "--save-model-dir",
        default="faiss_models",
        help="Directory to persist trained Faiss PQ models/codebooks.",
    )
    return parser.parse_args()


def _method_name(index_type: str) -> str:
    return {
        "pq": "PQ(Faiss)",
        "opq": "OPQ(Faiss)",
        "rq": "RQ(Faiss)",
    }[index_type]


def _method_tag(index_type: str) -> str:
    return {
        "pq": "pq",
        "opq": "opq",
        "rq": "rq",
    }[index_type]


def _build_cpu_index(faiss, dim: int, m: int, nbits: int, index_type: str):
    if index_type == "pq":
        return faiss.IndexPQ(dim, m, nbits)
    if index_type == "opq":
        return faiss.index_factory(dim, f"OPQ{m}_{dim},PQ{m}x{nbits}")
    if index_type == "rq":
        return faiss.index_factory(dim, f"RQ{m}x{nbits}")
    raise ValueError(f"Unsupported index_type={index_type}")


def _build_index(faiss, dim: int, m: int, nbits: int, use_gpu: bool, gpu_id: int, index_type: str):
    cpu_index = _build_cpu_index(faiss, dim, m, nbits, index_type)
    if not use_gpu:
        return cpu_index

    if index_type != "pq":
        print(f"[WARN] GPU Faiss path is only enabled for pq right now. Falling back to CPU for index_type={index_type}.")
        return cpu_index

    if not hasattr(faiss, "StandardGpuResources"):
        print("[WARN] GPU Faiss not available in current install. Falling back to CPU Faiss.")
        return cpu_index
    res = faiss.StandardGpuResources()
    gpu_index = faiss.index_cpu_to_gpu(res, gpu_id, cpu_index)
    return gpu_index


def _to_float32(x) -> np.ndarray:
    return x.detach().cpu().numpy().astype("float32")


def _save_row(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = path.with_suffix(".jsonl")
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

    rows = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))

    fieldnames: list[str] = []
    seen: set[str] = set()
    for item in rows:
        for key in item.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    csv_path = path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _save_tgrc_pq_template(output_dir: Path, row: dict, args: argparse.Namespace) -> Path:
    cfg_dir = output_dir / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / f"{args.task}_M{args.M}_Ks{args.Ks}.json"
    payload = {
        "source": "faiss_baseline",
        "faiss_result": row,
        "tgrc_pq_train_template": {
            "data_root": args.data_root,
            "task": args.task,
            "M": args.M,
            "Ks": args.Ks,
            "baseline_type": args.index_type,
            "epochs": 80,
            "patience": 10,
            "lr": 2e-4,
            "batch_size": 1024,
            "pq_init_dir": "faiss_models",
            "feature_cache_dir": "runs/faiss_feature_cache",
            "hidden_dim": 512,
            "retrieval_dim": 64,
            "lift_hidden_dim": 256,
            "rec_weight": 1.0,
            "cross_rec_weight": 1.0,
            "qcl_weight": 0.10,
            "cl_weight": 0.01,
            "teacher_rank_weight": 0.10,
            "teacher_topk": 16,
            "teacher_temperature": 0.04,
            "selection_metric": "validation_avg_total",
        },
    }
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return cfg_path


def _save_faiss_models(
    faiss,
    image_index,
    text_index,
    output_dir: Path,
    args: argparse.Namespace,
    dim: int,
    nbits: int,
) -> dict:
    model_dir = output_dir / args.task
    model_dir.mkdir(parents=True, exist_ok=True)
    tag = _method_tag(args.index_type)

    image_cpu = faiss.index_gpu_to_cpu(image_index) if args.use_gpu_faiss and hasattr(faiss, "index_gpu_to_cpu") else image_index
    text_cpu = faiss.index_gpu_to_cpu(text_index) if args.use_gpu_faiss and hasattr(faiss, "index_gpu_to_cpu") else text_index

    image_index_path = model_dir / f"faiss_{tag}_image_M{args.M}_Ks{args.Ks}.index"
    text_index_path = model_dir / f"faiss_{tag}_text_M{args.M}_Ks{args.Ks}.index"
    faiss.write_index(image_cpu, str(image_index_path))
    faiss.write_index(text_cpu, str(text_index_path))

    pt_path = None
    pq_init_path = None
    if args.index_type == "pq":
        pq_image = image_cpu.pq
        pq_text = text_cpu.pq
        ksub = 1 << int(nbits)

        # centroids shape: (M, ksub, dsub)
        image_centroids = faiss.vector_to_array(pq_image.centroids).reshape(args.M, ksub, dim // args.M).astype(np.float32)
        text_centroids = faiss.vector_to_array(pq_text.centroids).reshape(args.M, ksub, dim // args.M).astype(np.float32)

        try:
            import torch

            pt_path = model_dir / f"faiss_pq_M{args.M}_Ks{args.Ks}.pt"
            pq_init_path = model_dir / f"pq_M{args.M}_Ks{args.Ks}.pt"
            payload = {
                "task": args.task,
                "M": args.M,
                "Ks": args.Ks,
                "dim": dim,
                "nbits": int(nbits),
                "image_codebooks": torch.from_numpy(image_centroids),
                "text_codebooks": torch.from_numpy(text_centroids),
                "image_index_path": str(image_index_path),
                "text_index_path": str(text_index_path),
            }
            torch.save(payload, pt_path)
            if pq_init_path.exists() or pq_init_path.is_symlink():
                pq_init_path.unlink()
            pq_init_path.symlink_to(pt_path.name)
        except Exception:
            pt_path = None
            pq_init_path = None

    meta_path = model_dir / f"faiss_{tag}_M{args.M}_Ks{args.Ks}.json"
    meta = {
        "method": _method_name(args.index_type),
        "index_type": args.index_type,
        "task": args.task,
        "M": args.M,
        "Ks": args.Ks,
        "dim": dim,
        "nbits": int(nbits),
        "image_index_path": str(image_index_path),
        "text_index_path": str(text_index_path),
        "pt_path": str(pt_path) if pt_path is not None else None,
        "pq_init_path": str(pq_init_path) if pq_init_path is not None else None,
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return {
        "model_dir": str(model_dir),
        "image_index_path": str(image_index_path),
        "text_index_path": str(text_index_path),
        "pt_path": str(pt_path) if pt_path is not None else None,
        "pq_init_path": str(pq_init_path) if pq_init_path is not None else None,
        "meta_path": str(meta_path),
    }


def main() -> None:
    args = parse_args()
    from tgrc_pq.data import CrossModalDistillDataset, get_dataset_paths
    from tgrc_pq.metrics import evaluate_asymmetric_retrieval

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed in current env. Install with `pip install -r requirements.txt`."
        ) from exc
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError(
            "Faiss is not installed. Install faiss-cpu or faiss-gpu in your conda env."
        ) from exc

    np.random.seed(args.seed)

    student_dir, teacher_dir = get_dataset_paths(args.data_root, args.task)
    train_ds = CrossModalDistillDataset(student_dir, teacher_dir, split="train")
    test_ds = CrossModalDistillDataset(student_dir, teacher_dir, split="test")
    train_feats = train_ds.get_all_features()
    test_feats = test_ds.get_all_features()

    train_image = train_feats["image_feats"]
    train_text = train_feats["text_feats"]
    if args.train_limit is not None:
        train_image = train_image[: args.train_limit]
        train_text = train_text[: args.train_limit]

    test_image = test_feats["image_feats"]
    test_text = test_feats["text_feats"]

    dim = int(test_image.shape[1])
    nbits = int(round(math.log2(args.Ks)))
    if (1 << nbits) != args.Ks:
        raise ValueError(f"Ks must be power-of-two for IndexPQ. Got Ks={args.Ks}")

    print(
        f"[FAISS-{args.index_type.upper()}] task={args.task} M={args.M} Ks={args.Ks} bits={args.M * nbits} "
        f"dim={dim} train={len(train_image)} test={len(test_image)} gpu={args.use_gpu_faiss}"
    )

    image_index = _build_index(faiss, dim, args.M, nbits, args.use_gpu_faiss, args.faiss_gpu_id, args.index_type)
    text_index = _build_index(faiss, dim, args.M, nbits, args.use_gpu_faiss, args.faiss_gpu_id, args.index_type)

    train_image_np = _to_float32(train_image)
    train_text_np = _to_float32(train_text)
    test_image_np = _to_float32(test_image)
    test_text_np = _to_float32(test_text)

    image_index.train(train_image_np)
    text_index.train(train_text_np)

    saved_model_paths = _save_faiss_models(
        faiss=faiss,
        image_index=image_index,
        text_index=text_index,
        output_dir=Path(args.save_model_dir),
        args=args,
        dim=dim,
        nbits=nbits,
    )

    image_codes = image_index.sa_encode(test_image_np)
    text_codes = text_index.sa_encode(test_text_np)
    image_rec = image_index.sa_decode(image_codes)
    text_rec = text_index.sa_decode(text_codes)

    metrics = evaluate_asymmetric_retrieval(
        text_feats=torch.from_numpy(test_text_np),
        image_feats=torch.from_numpy(test_image_np),
        text_feats_pq=torch.from_numpy(text_rec),
        image_feats_pq=torch.from_numpy(image_rec),
        iids=test_feats["iids"],
        tiids=test_feats["tiids"],
    )

    row = {
        "task": args.task,
        "method": _method_name(args.index_type),
        "index_type": args.index_type,
        "M": args.M,
        "Ks": args.Ks,
        "bits": args.M * nbits,
        "train_limit": args.train_limit if args.train_limit is not None else -1,
        "use_gpu_faiss": args.use_gpu_faiss,
        "r1_t2i": metrics.r1_t2i,
        "r5_t2i": metrics.r5_t2i,
        "r10_t2i": metrics.r10_t2i,
        "avg_t2i": metrics.avg_t2i,
        "r1_i2t": metrics.r1_i2t,
        "r5_i2t": metrics.r5_i2t,
        "r10_i2t": metrics.r10_i2t,
        "avg_i2t": metrics.avg_i2t,
        "avg_total": metrics.avg_total,
    }
    row.update({f"faiss_model_{k}": v for k, v in saved_model_paths.items()})
    if args.index_type == "pq":
        cfg_path = _save_tgrc_pq_template(Path(args.output_dir), row, args)
        row["tgrc_pq_template_config"] = str(cfg_path)
    else:
        row["tgrc_pq_template_config"] = ""
    out_path = Path(args.output_dir) / f"{args.task}_faiss_results"
    _save_row(out_path, row)
    print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()

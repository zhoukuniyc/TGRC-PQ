from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np


TASK_DIRS = {
    "coco": "coco_retrieval",
    "coco_retrieval": "coco_retrieval",
    "f30k": "flickr30k",
    "flickr30k": "flickr30k",
    "open": "open",
    "openimages": "open",
    "open_image": "open",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Materialize zhoukun/LightCMR-Bench into the repo feature layout.")
    parser.add_argument("--dataset", default="zhoukun/LightCMR-Bench")
    parser.add_argument("--config", default=None, help="Optional Hugging Face dataset config name.")
    parser.add_argument("--output-root", default="data/lightcmr_bench")
    parser.add_argument("--task-col", default="task")
    parser.add_argument("--id-col", default="image_id")
    parser.add_argument("--student-image-col", default=None)
    parser.add_argument("--student-text-col", default=None)
    parser.add_argument("--teacher-image-col", default=None)
    parser.add_argument("--teacher-text-col", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--prefer-repo-files",
        action="store_true",
        help="Skip table parsing and directly download embeddings_* folders from dataset repo files.",
    )
    return parser.parse_args()


def _pick_column(columns: list[str], required: tuple[str, ...], preferred: tuple[str, ...]) -> str:
    lowered = {col.lower(): col for col in columns}
    for name in preferred:
        if name.lower() in lowered:
            return lowered[name.lower()]
    candidates = []
    for col in columns:
        low = col.lower()
        if all(token in low for token in required):
            candidates.append(col)
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        return sorted(candidates, key=len)[0]
    raise ValueError(f"Cannot infer column for tokens {required}. Available columns: {columns}")


def _infer_columns(columns: list[str], args: argparse.Namespace) -> dict[str, str]:
    return {
        "student_image": args.student_image_col
        or _pick_column(columns, ("image", "64"), ("student_image", "image_64", "image_mini", "image_feat")),
        "student_text": args.student_text_col
        or _pick_column(columns, ("text", "64"), ("student_text", "text_64", "text_mini", "text_feat")),
        "teacher_image": args.teacher_image_col
        or _pick_column(columns, ("image", "1024"), ("teacher_image", "image_1024", "image_large", "teacher_image_feat")),
        "teacher_text": args.teacher_text_col
        or _pick_column(columns, ("text", "1024"), ("teacher_text", "text_1024", "text_large", "teacher_text_feat")),
    }


def _download_repo_embeddings(dataset: str, output_root: Path) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Missing dependency: install with `pip install -r requirements.txt`.", file=sys.stderr)
        raise

    cache_dir = Path(
        snapshot_download(
            repo_id=dataset,
            repo_type="dataset",
            allow_patterns=["embeddings_mini_d64/**", "embeddings_large_d1024/**"],
        )
    )
    copied = 0
    for folder in ("embeddings_mini_d64", "embeddings_large_d1024"):
        src = cache_dir / folder
        if src.exists():
            dst = output_root / folder
            shutil.copytree(src, dst, dirs_exist_ok=True)
            copied += 1
            print(f"Copied {src} -> {dst}")
    if copied == 0:
        raise RuntimeError(
            "Could not find embeddings folders in repo files. "
            "Please open the dataset Files tab and check folder names."
        )


def _as_array(values: list[Any]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D embedding array, got shape {arr.shape}")
    return arr


def _task_name(value: Any) -> str:
    key = str(value).lower()
    if key not in TASK_DIRS:
        raise ValueError(f"Unknown task value '{value}'. Known task aliases: {sorted(TASK_DIRS)}")
    return TASK_DIRS[key]


def _write_split(rows, split: str, output_root: Path, columns: dict[str, str], id_col: str, task_col: str | None) -> None:
    row_count = len(rows)
    if row_count == 0:
        return

    if task_col and task_col in rows.column_names:
        task_values = sorted(set(rows[task_col]))
    else:
        task_values = ["all"]

    for task_value in task_values:
        if task_value == "all":
            part = rows
            task_dir = "all"
        else:
            part = rows.filter(lambda item, task_value=task_value: item[task_col] == task_value)
            task_dir = _task_name(task_value)

        ids = [{"image_id": item} for item in part[id_col]]
        student_dir = output_root / "embeddings_mini_d64" / task_dir / split
        teacher_dir = output_root / "embeddings_large_d1024" / task_dir / split
        student_dir.mkdir(parents=True, exist_ok=True)
        teacher_dir.mkdir(parents=True, exist_ok=True)

        np.save(student_dir / "image.npy", _as_array(part[columns["student_image"]]))
        np.save(student_dir / "text.npy", _as_array(part[columns["student_text"]]))
        np.save(teacher_dir / "image.npy", _as_array(part[columns["teacher_image"]]))
        np.save(teacher_dir / "text.npy", _as_array(part[columns["teacher_text"]]))

        for directory in (student_dir, teacher_dir):
            with (directory / "ids.json").open("w", encoding="utf-8") as f:
                json.dump(ids, f, ensure_ascii=False)

        print(f"Wrote {len(part):,} rows: task={task_dir} split={split}")


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    if args.prefer_repo_files:
        _download_repo_embeddings(args.dataset, output_root)
        return

    try:
        from datasets import Dataset, DatasetDict, load_dataset
    except ImportError:
        print("Missing dependency: install with `pip install -r requirements.txt`.", file=sys.stderr)
        raise

    if args.config:
        loaded = load_dataset(args.dataset, args.config, trust_remote_code=args.trust_remote_code)
    else:
        loaded = load_dataset(args.dataset, trust_remote_code=args.trust_remote_code)

    if isinstance(loaded, DatasetDict):
        first_split = next(iter(loaded.values()))
        split_items = loaded.items()
    elif isinstance(loaded, Dataset):
        first_split = loaded
        split_items = [("train", loaded)]
    else:
        raise TypeError(f"Unexpected dataset object: {type(loaded)}")

    try:
        columns = _infer_columns(first_split.column_names, args)
    except ValueError as exc:
        # Common case: default table is only id/image_id/caption. Fall back to repo file download.
        lower_cols = {col.lower() for col in first_split.column_names}
        if {"id", "image_id", "caption"}.issubset(lower_cols):
            print(
                "Detected metadata-only columns (id/image_id/caption). "
                "Falling back to downloading embeddings folders from repo files."
            )
            _download_repo_embeddings(args.dataset, output_root)
            return
        raise exc
    if args.id_col not in first_split.column_names:
        raise ValueError(f"ID column '{args.id_col}' not found. Available columns: {first_split.column_names}")

    task_col = args.task_col if args.task_col in first_split.column_names else None
    print(f"Using columns: {columns}")
    for split, rows in split_items:
        _write_split(rows, split, output_root, columns, args.id_col, task_col)


if __name__ == "__main__":
    main()

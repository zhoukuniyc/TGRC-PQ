from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


TASK_DIRS = {
    "coco": "coco_retrieval",
    "f30k": "flickr30k",
    "flickr30k": "flickr30k",
    "open": "open",
    "openimages": "open",
}


def get_dataset_paths(data_root: str | Path, task: str) -> tuple[Path, Path]:
    task_key = task.lower()
    if task_key not in TASK_DIRS:
        raise ValueError(f"Unknown task '{task}'. Expected one of {sorted(TASK_DIRS)}")

    root = Path(data_root)
    task_dir = TASK_DIRS[task_key]
    student_dir = root / "embeddings_mini_d64" / task_dir
    teacher_dir = root / "embeddings_large_d1024" / task_dir
    return student_dir, teacher_dir


class CrossModalDistillDataset(Dataset):
    """Loads paired 64D student features and 1024D teacher features."""

    def __init__(self, student_dir: str | Path, teacher_dir: str | Path, split: str = "train"):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported split '{split}'")

        self.student_split = Path(student_dir) / split
        self.teacher_split = Path(teacher_dir) / split
        self.ids = self._load_ids(self.student_split / "ids.json")
        self.image_feats = self._load_npy(self.student_split / "image.npy")
        self.text_feats = self._load_npy(self.student_split / "text.npy")
        self.teacher_image_feats = self._load_npy(self.teacher_split / "image.npy")
        self.teacher_text_feats = self._load_npy(self.teacher_split / "text.npy")

        n_items = len(self.ids)
        shapes = [
            self.image_feats.shape[0],
            self.text_feats.shape[0],
            self.teacher_image_feats.shape[0],
            self.teacher_text_feats.shape[0],
        ]
        if any(n != n_items for n in shapes):
            raise ValueError(f"Feature/id count mismatch for {self.student_split}: ids={n_items}, arrays={shapes}")

    @staticmethod
    def _load_npy(path: Path) -> torch.Tensor:
        if not path.exists():
            raise FileNotFoundError(path)
        return torch.from_numpy(np.load(path)).float()

    @staticmethod
    def _load_ids(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open("r", encoding="utf-8") as f:
            ids = json.load(f)
        if not isinstance(ids, list):
            raise ValueError(f"Expected list in {path}")
        return ids

    @staticmethod
    def _image_id(entry: dict[str, Any]) -> Any:
        return entry.get("image_id", entry.get("id"))

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        image_id = self._image_id(self.ids[idx])
        return {
            "iid": image_id,
            "tid": image_id,
            "image_feat": self.image_feats[idx],
            "text_feat": self.text_feats[idx],
            "teacher_image_feat": self.teacher_image_feats[idx],
            "teacher_text_feat": self.teacher_text_feats[idx],
        }

    def get_all_features(self) -> dict[str, Any]:
        ids = [self._image_id(entry) for entry in self.ids]
        return {
            "image_feats": self.image_feats,
            "text_feats": self.text_feats,
            "teacher_image_feats": self.teacher_image_feats,
            "teacher_text_feats": self.teacher_text_feats,
            "iids": ids,
            "tiids": ids,
        }


def distill_collate_fn(batch: list[dict[str, Any]]):
    return (
        torch.stack([item["text_feat"] for item in batch]),
        torch.stack([item["image_feat"] for item in batch]),
        torch.stack([item["teacher_text_feat"] for item in batch]),
        torch.stack([item["teacher_image_feat"] for item in batch]),
        [item["iid"] for item in batch],
        [item["tid"] for item in batch],
    )

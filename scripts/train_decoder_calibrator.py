from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tgrc_pq.data import CrossModalDistillDataset, get_dataset_paths
from tgrc_pq.metrics import evaluate_asymmetric_retrieval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a lightweight decoder/query calibrator on top of fixed Faiss quantized features.")
    parser.add_argument("--data-root", default="data/lightcmr_bench")
    parser.add_argument("--task", default="f30k", choices=["f30k", "flickr30k", "coco", "open", "openimages"])
    parser.add_argument("--M", type=int, required=True)
    parser.add_argument("--Ks", type=int, default=256)
    parser.add_argument("--pq-init-dir", default="faiss_models")
    parser.add_argument("--baseline-type", choices=["pq", "opq", "rq"], default="pq")
    parser.add_argument("--output-dir", default="runs/tgrc_pq/decoder_calibrator")
    parser.add_argument("--feature-cache-dir", default="runs/faiss_feature_cache")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--retrieval-dim", type=int, default=64)
    parser.add_argument("--lift-hidden-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--rec-weight", type=float, default=1.0)
    parser.add_argument("--cross-rec-weight", type=float, default=1.0)
    parser.add_argument("--qcl-weight", type=float, default=0.05)
    parser.add_argument("--cl-weight", type=float, default=0.01)
    parser.add_argument("--teacher-rank-weight", type=float, default=0.0)
    parser.add_argument("--teacher-topk", type=int, default=0)
    parser.add_argument("--global-teacher-rank-weight", type=float, default=0.0)
    parser.add_argument("--global-teacher-topk", type=int, default=0)
    parser.add_argument("--gated-calibrator", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--teacher-temperature", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume-calibrator", default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def baseline_method_name(baseline_type: str) -> str:
    return {
        "pq": "FaissPQ+ResidualDecoderCalibrator",
        "opq": "FaissOPQ+ResidualDecoderCalibrator",
        "rq": "FaissRQ+ResidualDecoderCalibrator",
    }[baseline_type]


def baseline_index_tag(baseline_type: str) -> str:
    return {
        "pq": "pq",
        "opq": "opq",
        "rq": "rq",
    }[baseline_type]


class ResidualCalibrator(nn.Module):
    def __init__(self, dim: int = 64, hidden_dim: int = 256, gated: bool = False):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.gated = gated
        if gated:
            self.gate = nn.Linear(dim, dim)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.fc2(F.gelu(self.fc1(x)))
        if self.gated:
            residual = torch.sigmoid(self.gate(x)) * residual
        return x + residual


class RetrievalLiftHead(nn.Module):
    def __init__(self, input_dim: int = 64, output_dim: int = 64, hidden_dim: int = 256):
        super().__init__()
        self.output_dim = output_dim
        if output_dim == input_dim:
            self.net = nn.Identity()
        else:
            self.base = nn.Linear(input_dim, output_dim, bias=False)
            self.res_fc1 = nn.Linear(input_dim, hidden_dim)
            self.res_fc2 = nn.Linear(hidden_dim, output_dim)
            with torch.no_grad():
                self.base.weight.zero_()
                self.base.weight[:input_dim, :input_dim].copy_(torch.eye(input_dim))
                nn.init.zeros_(self.res_fc2.weight)
                nn.init.zeros_(self.res_fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.output_dim == x.shape[-1]:
            return x
        return self.base(x) + self.res_fc2(F.gelu(self.res_fc1(x)))


class CrossModalCalibrator(nn.Module):
    def __init__(
        self,
        dim: int = 64,
        hidden_dim: int = 256,
        gated: bool = False,
        retrieval_dim: int = 64,
        lift_hidden_dim: int = 256,
    ):
        super().__init__()
        self.image_decoder = ResidualCalibrator(dim, hidden_dim, gated)
        self.text_decoder = ResidualCalibrator(dim, hidden_dim, gated)
        self.image_query = ResidualCalibrator(dim, hidden_dim, gated)
        self.text_query = ResidualCalibrator(dim, hidden_dim, gated)
        self.image_gallery_head = RetrievalLiftHead(dim, retrieval_dim, lift_hidden_dim)
        self.text_gallery_head = RetrievalLiftHead(dim, retrieval_dim, lift_hidden_dim)
        self.image_query_head = RetrievalLiftHead(dim, retrieval_dim, lift_hidden_dim)
        self.text_query_head = RetrievalLiftHead(dim, retrieval_dim, lift_hidden_dim)


def positive_mask(ids: list[str], device: torch.device) -> torch.Tensor:
    ids = [str(item) for item in ids]
    return torch.tensor([[left == right for right in ids] for left in ids], dtype=torch.bool, device=device)


def multipositive_ce(query: torch.Tensor, key: torch.Tensor, mask: torch.Tensor, temperature: float) -> torch.Tensor:
    query = F.normalize(query, dim=-1)
    key = F.normalize(key, dim=-1)
    logits = query @ key.T / temperature
    positives = mask.float()
    counts = positives.sum(dim=1).clamp_min(1.0)
    return -((positives * F.log_softmax(logits, dim=1)).sum(dim=1) / counts).mean()


def teacher_rank_kl(
    query: torch.Tensor,
    key: torch.Tensor,
    teacher_query: torch.Tensor,
    teacher_key: torch.Tensor,
    temperature: float,
    teacher_temperature: float,
    topk: int = 0,
) -> torch.Tensor:
    query = F.normalize(query, dim=-1)
    key = F.normalize(key, dim=-1)
    logits = query @ key.T / temperature
    teacher_query = F.normalize(teacher_query, dim=-1)
    teacher_key = F.normalize(teacher_key, dim=-1)
    teacher_logits = teacher_query @ teacher_key.T / teacher_temperature
    if topk and 0 < topk < teacher_logits.shape[1]:
        # Focus distillation on teacher-selected hard negatives instead of
        # spending probability mass on many unrelated batch items.
        top_idx = teacher_logits.topk(topk, dim=1).indices
        teacher_logits = teacher_logits.gather(1, top_idx)
        logits = logits.gather(1, top_idx)
    targets = F.softmax(teacher_logits, dim=1).detach()
    return F.kl_div(F.log_softmax(logits, dim=1), targets, reduction="batchmean")


def teacher_rank_kl_candidates(
    query: torch.Tensor,
    key_candidates: torch.Tensor,
    teacher_query: torch.Tensor,
    teacher_key_candidates: torch.Tensor,
    temperature: float,
    teacher_temperature: float,
) -> torch.Tensor:
    query = F.normalize(query, dim=-1)
    key_candidates = F.normalize(key_candidates, dim=-1)
    logits = torch.einsum("bd,bkd->bk", query, key_candidates) / temperature
    teacher_query = F.normalize(teacher_query, dim=-1)
    teacher_key_candidates = F.normalize(teacher_key_candidates, dim=-1)
    teacher_logits = torch.einsum("bd,bkd->bk", teacher_query, teacher_key_candidates) / teacher_temperature
    targets = F.softmax(teacher_logits, dim=1).detach()
    return F.kl_div(F.log_softmax(logits, dim=1), targets, reduction="batchmean")


@torch.no_grad()
def compute_global_teacher_topk(
    query_feats: torch.Tensor,
    key_feats: torch.Tensor,
    topk: int,
    cache_path: Path,
    chunk_size: int = 512,
) -> torch.Tensor:
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu")

    query_feats = F.normalize(query_feats, dim=-1)
    key_feats = F.normalize(key_feats, dim=-1)
    all_topk = []
    for start in range(0, query_feats.shape[0], chunk_size):
        end = min(start + chunk_size, query_feats.shape[0])
        sims = query_feats[start:end] @ key_feats.T
        all_topk.append(torch.topk(sims, k=topk, dim=1).indices.cpu())
    topk_idx = torch.cat(all_topk, dim=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(topk_idx, cache_path)
    return topk_idx


@torch.no_grad()
def quantize_dataset_faiss(
    ds: CrossModalDistillDataset,
    task: str,
    baseline_type: str,
    model_root: str | Path,
    cache_root: str | Path,
    m: int,
    ks: int,
) -> dict[str, object]:
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError("Faiss is required for decoder calibration experiments.") from exc

    feats = ds.get_all_features()
    split = ds.student_split.name
    cache_dir = Path(cache_root) / task / f"{baseline_type}_M{m}_Ks{ks}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{split}.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu")
        return {**feats, "image_pq": cached["image_pq"], "text_pq": cached["text_pq"]}

    model_dir = Path(model_root) / task
    tag = baseline_index_tag(baseline_type)
    image_index_path = model_dir / f"faiss_{tag}_image_M{m}_Ks{ks}.index"
    text_index_path = model_dir / f"faiss_{tag}_text_M{m}_Ks{ks}.index"
    if not image_index_path.exists() or not text_index_path.exists():
        raise FileNotFoundError(
            f"Missing Faiss index for baseline_type={baseline_type}: "
            f"{image_index_path} / {text_index_path}"
        )

    image_index = faiss.read_index(str(image_index_path))
    text_index = faiss.read_index(str(text_index_path))

    image_np = feats["image_feats"].cpu().numpy().astype("float32")
    text_np = feats["text_feats"].cpu().numpy().astype("float32")
    image_pq = torch.from_numpy(image_index.sa_decode(image_index.sa_encode(image_np))).float()
    text_pq = torch.from_numpy(text_index.sa_decode(text_index.sa_encode(text_np))).float()
    torch.save({"image_pq": image_pq, "text_pq": text_pq}, cache_path)
    return {
        **feats,
        "image_pq": image_pq,
        "text_pq": text_pq,
    }


@torch.no_grad()
def evaluate(calib: CrossModalCalibrator, data: dict[str, object], device: torch.device):
    calib.eval()
    image_feats = data["image_feats"].to(device)
    text_feats = data["text_feats"].to(device)
    image_pq = data["image_pq"].to(device)
    text_pq = data["text_pq"].to(device)
    image_gallery = calib.image_gallery_head(calib.image_decoder(image_pq))
    text_gallery = calib.text_gallery_head(calib.text_decoder(text_pq))
    image_query = calib.image_query_head(calib.image_query(image_feats))
    text_query = calib.text_query_head(calib.text_query(text_feats))
    return evaluate_asymmetric_retrieval(
        text_feats=text_query.cpu(),
        image_feats=image_query.cpu(),
        text_feats_pq=text_gallery.cpu(),
        image_feats_pq=image_gallery.cpu(),
        iids=data["iids"],
        tiids=data["tiids"],
    )


def save_row(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    csv_path = path.with_suffix(".csv")
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    student_dir, teacher_dir = get_dataset_paths(args.data_root, args.task)
    train_ds = CrossModalDistillDataset(student_dir, teacher_dir, "train")
    val_ds = CrossModalDistillDataset(student_dir, teacher_dir, "val")
    test_ds = CrossModalDistillDataset(student_dir, teacher_dir, "test")

    train_data = quantize_dataset_faiss(
        ds=train_ds,
        task=args.task,
        baseline_type=args.baseline_type,
        model_root=args.pq_init_dir,
        cache_root=args.feature_cache_dir,
        m=args.M,
        ks=args.Ks,
    )
    val_data = quantize_dataset_faiss(
        ds=val_ds,
        task=args.task,
        baseline_type=args.baseline_type,
        model_root=args.pq_init_dir,
        cache_root=args.feature_cache_dir,
        m=args.M,
        ks=args.Ks,
    )
    test_data = quantize_dataset_faiss(
        ds=test_ds,
        task=args.task,
        baseline_type=args.baseline_type,
        model_root=args.pq_init_dir,
        cache_root=args.feature_cache_dir,
        m=args.M,
        ks=args.Ks,
    )
    print(
        f"[FAISS-DECODE] baseline={args.baseline_type} task={args.task} "
        f"M={args.M} Ks={args.Ks} cache_root={args.feature_cache_dir}"
    )

    train_ids = [str(item) for item in train_data["iids"]]
    id_to_int = {item: idx for idx, item in enumerate(sorted(set(train_ids)))}
    id_tensor = torch.tensor([id_to_int[item] for item in train_ids], dtype=torch.long)
    sample_idx = torch.arange(len(train_ids), dtype=torch.long)
    dataset = TensorDataset(
        train_data["image_feats"],
        train_data["text_feats"],
        train_data["image_pq"],
        train_data["text_pq"],
        train_data["teacher_image_feats"],
        train_data["teacher_text_feats"],
        id_tensor,
        sample_idx,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=device.type == "cuda")

    global_t2i_topk = None
    global_i2t_topk = None
    if args.global_teacher_topk > 0:
        cache_dir = Path(args.feature_cache_dir) / args.task / f"{args.baseline_type}_M{args.M}_Ks{args.Ks}" / "teacher_global_topk"
        global_t2i_topk = compute_global_teacher_topk(
            train_data["teacher_text_feats"],
            train_data["teacher_image_feats"],
            args.global_teacher_topk,
            cache_dir / f"t2i_topk{args.global_teacher_topk}.pt",
        )
        global_i2t_topk = compute_global_teacher_topk(
            train_data["teacher_image_feats"],
            train_data["teacher_text_feats"],
            args.global_teacher_topk,
            cache_dir / f"i2t_topk{args.global_teacher_topk}.pt",
        )
        full_image_pq = train_data["image_pq"].to(device)
        full_text_pq = train_data["text_pq"].to(device)
        full_teacher_image = train_data["teacher_image_feats"]
        full_teacher_text = train_data["teacher_text_feats"]
        print(
            f"[GLOBAL-TEACHER] topk={args.global_teacher_topk} "
            f"weight={args.global_teacher_rank_weight:.3f}"
        )

    calib = CrossModalCalibrator(
        64,
        args.hidden_dim,
        args.gated_calibrator,
        args.retrieval_dim,
        args.lift_hidden_dim,
    ).to(device)
    if args.resume_calibrator:
        calib.load_state_dict(torch.load(args.resume_calibrator, map_location=device))
        print(f"[RESUME] calibrator={args.resume_calibrator}")
    optimizer = torch.optim.AdamW(calib.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    out = Path(args.output_dir)
    if args.baseline_type == "pq":
        stem = f"{args.task}-M{args.M}-K{args.Ks}-decoder-calibrator-best.pth"
        result_stem = f"{args.task}_decoder_calibrator"
    else:
        stem = f"{args.task}-{args.baseline_type}-M{args.M}-K{args.Ks}-decoder-calibrator-best.pth"
        result_stem = f"{args.task}_{args.baseline_type}_decoder_calibrator"
    ckpt_path = out / "checkpoints" / stem
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    result_path = out / "logs" / result_stem

    init_val = evaluate(calib, val_data, device)
    init_test = evaluate(calib, test_data, device)
    best_val = init_val.avg_total
    best_epoch = 0
    no_improve = 0
    torch.save(calib.state_dict(), ckpt_path)
    print(f"[INIT] val_avg_total={init_val.avg_total:.6f} test_avg_total={init_test.avg_total:.6f}")

    for epoch in range(1, args.epochs + 1):
        calib.train()
        loss_sum = 0.0
        batches = 0
        for image, text, image_pq, text_pq, teacher_image, teacher_text, ids, batch_indices in loader:
            image = image.to(device, non_blocking=True)
            text = text.to(device, non_blocking=True)
            image_pq = image_pq.to(device, non_blocking=True)
            text_pq = text_pq.to(device, non_blocking=True)
            teacher_image = teacher_image.to(device, non_blocking=True)
            teacher_text = teacher_text.to(device, non_blocking=True)
            ids = ids.to(device, non_blocking=True)
            batch_indices = batch_indices.to(device, non_blocking=True)

            image_gallery_base = calib.image_decoder(image_pq)
            text_gallery_base = calib.text_decoder(text_pq)
            image_query_base = calib.image_query(image)
            text_query_base = calib.text_query(text)
            image_gallery = calib.image_gallery_head(image_gallery_base)
            text_gallery = calib.text_gallery_head(text_gallery_base)
            image_query = calib.image_query_head(image_query_base)
            text_query = calib.text_query_head(text_query_base)
            mask = ids[:, None].eq(ids[None, :])

            rec = F.mse_loss(image_gallery_base, image) + F.mse_loss(text_gallery_base, text)
            cross_rec = F.mse_loss(image_gallery_base, text) + F.mse_loss(text_gallery_base, image)
            qcl = (
                multipositive_ce(text_query, image_gallery, mask, args.temperature)
                + multipositive_ce(image_query, text_gallery, mask, args.temperature)
            ) / 2.0
            cl = (
                multipositive_ce(text_gallery, image_gallery, mask, args.temperature)
                + multipositive_ce(image_gallery, text_gallery, mask, args.temperature)
            ) / 2.0
            teacher_rank = (
                teacher_rank_kl(
                    text_query,
                    image_gallery,
                    teacher_text,
                    teacher_image,
                    args.temperature,
                    args.teacher_temperature,
                    args.teacher_topk,
                )
                + teacher_rank_kl(
                    image_query,
                    text_gallery,
                    teacher_image,
                    teacher_text,
                    args.temperature,
                    args.teacher_temperature,
                    args.teacher_topk,
                )
            ) / 2.0
            global_teacher_rank = torch.tensor(0.0, device=device)
            if args.global_teacher_topk > 0 and args.global_teacher_rank_weight > 0.0:
                img_cand_idx = global_t2i_topk[batch_indices.cpu()].to(device, non_blocking=True)
                txt_cand_idx = global_i2t_topk[batch_indices.cpu()].to(device, non_blocking=True)

                image_gallery_candidates = calib.image_gallery_head(calib.image_decoder(full_image_pq[img_cand_idx.reshape(-1)])).view(
                    image.shape[0], args.global_teacher_topk, -1
                )
                text_gallery_candidates = calib.text_gallery_head(calib.text_decoder(full_text_pq[txt_cand_idx.reshape(-1)])).view(
                    text.shape[0], args.global_teacher_topk, -1
                )
                teacher_image_candidates = full_teacher_image[img_cand_idx.cpu()].to(device, non_blocking=True)
                teacher_text_candidates = full_teacher_text[txt_cand_idx.cpu()].to(device, non_blocking=True)
                global_teacher_rank = (
                    teacher_rank_kl_candidates(
                        text_query,
                        image_gallery_candidates,
                        teacher_text,
                        teacher_image_candidates,
                        args.temperature,
                        args.teacher_temperature,
                    )
                    + teacher_rank_kl_candidates(
                        image_query,
                        text_gallery_candidates,
                        teacher_image,
                        teacher_text_candidates,
                        args.temperature,
                        args.teacher_temperature,
                    )
                ) / 2.0
            loss = (
                args.rec_weight * rec
                + args.cross_rec_weight * cross_rec
                + args.qcl_weight * qcl
                + args.cl_weight * cl
                + args.teacher_rank_weight * teacher_rank
                + args.global_teacher_rank_weight * global_teacher_rank
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach().cpu())
            batches += 1

        scheduler.step()
        val = evaluate(calib, val_data, device)
        improved = val.avg_total > best_val
        if improved:
            best_val = val.avg_total
            best_epoch = epoch
            no_improve = 0
            torch.save(calib.state_dict(), ckpt_path)
        else:
            no_improve += 1
        print(
            f"[EPOCH] epoch={epoch} train_loss={loss_sum / max(1, batches):.6f} "
            f"val_avg_total={val.avg_total:.6f} best_val_avg_total={best_val:.6f} "
            f"best_epoch={best_epoch} no_improve={no_improve}/{args.patience} "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )
        if no_improve >= args.patience:
            break

    calib.load_state_dict(torch.load(ckpt_path, map_location=device))
    final = evaluate(calib, test_data, device)
    row = {
        "task": args.task,
        "baseline_type": args.baseline_type,
        "num_vec": args.M,
        "num_word": args.Ks,
        "bits": args.M * math.log2(args.Ks),
        "method": baseline_method_name(args.baseline_type),
        "hidden_dim": args.hidden_dim,
        "retrieval_dim": args.retrieval_dim,
        "lift_hidden_dim": args.lift_hidden_dim,
        "lr": args.lr,
        "rec_weight": args.rec_weight,
        "cross_rec_weight": args.cross_rec_weight,
        "qcl_weight": args.qcl_weight,
        "cl_weight": args.cl_weight,
        "teacher_rank_weight": args.teacher_rank_weight,
        "teacher_topk": args.teacher_topk,
        "global_teacher_rank_weight": args.global_teacher_rank_weight,
        "global_teacher_topk": args.global_teacher_topk,
        "gated_calibrator": args.gated_calibrator,
        "resume_calibrator": args.resume_calibrator or "",
        "best_epoch": best_epoch,
        "best_val_avg_total": best_val,
        "init_val_avg_total": init_val.avg_total,
        "init_avg_total": init_test.avg_total,
        "final_avg_total": final.avg_total,
        **{f"final_{k}": v for k, v in final.to_dict().items() if k != "avg_total"},
        "best_model_path": str(ckpt_path),
    }
    save_row(result_path, row)
    print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()

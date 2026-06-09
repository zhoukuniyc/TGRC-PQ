from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Iterable


COMPONENT_VARIANTS = [
    {
        "row_id": "faiss_only",
        "display_name": "PQ(Faiss) only",
        "source": "faiss",
        "rec_weight": 0.0,
        "cross_rec_weight": 0.0,
        "qcl_weight": 0.0,
        "cl_weight": 0.0,
        "teacher_rank_weight": 0.0,
        "teacher_topk": 0,
    },
    {
        "row_id": "rec_only",
        "display_name": "+ reconstruction",
        "source": "supplementary",
        "variant": "rec_only",
        "rec_weight": 1.0,
        "cross_rec_weight": 0.0,
        "qcl_weight": 0.0,
        "cl_weight": 0.0,
        "teacher_rank_weight": 0.0,
        "teacher_topk": 0,
    },
    {
        "row_id": "rec_cross",
        "display_name": "+ cross reconstruction",
        "source": "supplementary",
        "variant": "rec_cross",
        "rec_weight": 1.0,
        "cross_rec_weight": 1.0,
        "qcl_weight": 0.0,
        "cl_weight": 0.0,
        "teacher_rank_weight": 0.0,
        "teacher_topk": 0,
    },
    {
        "row_id": "rec_cross_qcl",
        "display_name": "+ query contrastive",
        "source": "supplementary",
        "variant": "rec_cross_qcl",
        "rec_weight": 1.0,
        "cross_rec_weight": 1.0,
        "qcl_weight": 0.10,
        "cl_weight": 0.0,
        "teacher_rank_weight": 0.0,
        "teacher_topk": 0,
    },
    {
        "row_id": "rec_cross_qcl_cl",
        "display_name": "+ gallery contrastive",
        "source": "supplementary",
        "variant": "rec_cross_qcl_cl",
        "rec_weight": 1.0,
        "cross_rec_weight": 1.0,
        "qcl_weight": 0.10,
        "cl_weight": 0.01,
        "teacher_rank_weight": 0.0,
        "teacher_topk": 0,
    },
    {
        "row_id": "full",
        "display_name": "Full TGRC-PQ",
        "source": "locked",
        "rec_weight": 1.0,
        "cross_rec_weight": 1.0,
        "qcl_weight": 0.10,
        "cl_weight": 0.01,
        "teacher_rank_weight": 0.10,
        "teacher_topk": 16,
    },
]


SENSITIVITY_VARIANTS = [
    {
        "factor": "qcl_weight",
        "value": "0.05",
        "source": "supplementary",
        "variant": "qcl_005",
    },
    {
        "factor": "qcl_weight",
        "value": "0.10",
        "source": "locked",
        "variant": "full",
    },
    {
        "factor": "qcl_weight",
        "value": "0.20",
        "source": "supplementary",
        "variant": "qcl_020",
    },
    {
        "factor": "teacher_rank_weight",
        "value": "0.05",
        "source": "supplementary",
        "variant": "teacher_rank_005",
    },
    {
        "factor": "teacher_rank_weight",
        "value": "0.10",
        "source": "locked",
        "variant": "full",
    },
    {
        "factor": "teacher_rank_weight",
        "value": "0.20",
        "source": "supplementary",
        "variant": "teacher_rank_020",
    },
    {
        "factor": "teacher_topk",
        "value": "8",
        "source": "supplementary",
        "variant": "teacher_topk_8",
    },
    {
        "factor": "teacher_topk",
        "value": "16",
        "source": "locked",
        "variant": "full",
    },
    {
        "factor": "teacher_topk",
        "value": "32",
        "source": "supplementary",
        "variant": "teacher_topk_32",
    },
]


EXTENDED_SENSITIVITY_VARIANTS = [
    {
        "factor": "qcl_weight",
        "value": "0.01",
        "source": "supplementary",
        "variant": "qcl_001",
    },
    {
        "factor": "qcl_weight",
        "value": "0.02",
        "source": "supplementary",
        "variant": "qcl_002",
    },
    {
        "factor": "teacher_rank_weight",
        "value": "0.30",
        "source": "supplementary",
        "variant": "teacher_rank_030",
    },
    {
        "factor": "teacher_rank_weight",
        "value": "0.40",
        "source": "supplementary",
        "variant": "teacher_rank_040",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect supplementary component-ablation and hyperparameter-sensitivity tables."
    )
    parser.add_argument("--experiment-root", "--support-root", dest="experiment_root", default="runs/supplementary_experiments")
    parser.add_argument("--locked-summary-root", default="runs/locked_main_table/summary")
    parser.add_argument("--faiss-baseline-dir", default="runs/faiss_baseline")
    parser.add_argument("--output-dir", default="runs/supplementary_experiments/summary")
    parser.add_argument("--task", default="coco")
    parser.add_argument("--baseline-type", default="pq", choices=["pq", "opq", "rq"])
    parser.add_argument("--M", type=int, default=4)
    parser.add_argument("--Ks", type=int, default=256)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--include-extended-sensitivity", action="store_true")
    parser.add_argument("--strict", action="store_true", help="Fail when any expected variant result is missing.")
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def as_float(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def fmt(value: float | None, digits: int = 4) -> str:
    if value is None or math.isnan(value):
        return ""
    return f"{value:.{digits}f}"


def mean(values: Iterable[float]) -> float | None:
    vals = list(values)
    if not vals:
        return None
    return sum(vals) / len(vals)


def stdev(values: Iterable[float]) -> float | None:
    vals = list(values)
    if len(vals) <= 1:
        return 0.0 if vals else None
    return statistics.stdev(vals)


def find_row(rows: list[dict[str, str]], *, task: str, baseline_type: str | None, m: int, ks: int) -> dict[str, str] | None:
    for row in rows:
        row_task = row.get("task")
        row_m = row.get("M") or row.get("num_vec")
        row_ks = row.get("Ks") or row.get("num_word")
        if row_task != task or str(row_m) != str(m) or str(row_ks) != str(ks):
            continue
        if baseline_type is not None and row.get("baseline_type", baseline_type) != baseline_type:
            continue
        return row
    return None


def faiss_method_name(baseline_type: str) -> str:
    return {
        "pq": "PQ(Faiss)",
        "opq": "OPQ(Faiss)",
        "rq": "RQ(Faiss)",
    }[baseline_type]


def load_faiss_row(args: argparse.Namespace) -> dict[str, str] | None:
    path = Path(args.faiss_baseline_dir) / f"{args.task}_faiss_results.csv"
    rows = read_csv_rows(path)
    method = faiss_method_name(args.baseline_type)
    for row in rows:
        if (
            row.get("task") == args.task
            and row.get("method") == method
            and str(row.get("M")) == str(args.M)
            and str(row.get("Ks")) == str(args.Ks)
        ):
            return row
    return None


def comparison_path(
    *,
    root: Path,
    baseline_type: str,
    seed: int,
    variant: str | None = None,
) -> Path:
    if variant is None:
        return root / baseline_type / f"seed_{seed}" / f"{baseline_type}_main_table_comparison.csv"
    return root / variant / baseline_type / f"seed_{seed}" / f"{baseline_type}_main_table_comparison.csv"


def load_comparison_rows(
    args: argparse.Namespace,
    *,
    source: str,
    group: str | None = None,
    variant: str | None = None,
) -> tuple[list[dict[str, str]], list[str]]:
    rows: list[dict[str, str]] = []
    missing: list[str] = []
    if source == "locked":
        root = Path(args.locked_summary_root)
    elif source == "supplementary":
        if group is None or variant is None:
            raise ValueError("supplementary rows require group and variant")
        root = Path(args.experiment_root) / group / "summary"
    else:
        raise ValueError(f"unsupported source: {source}")

    for seed in args.seeds:
        path = comparison_path(root=root, baseline_type=args.baseline_type, seed=seed, variant=variant)
        row = find_row(read_csv_rows(path), task=args.task, baseline_type=args.baseline_type, m=args.M, ks=args.Ks)
        if row is None:
            missing.append(str(path))
        else:
            row = dict(row)
            row["seed"] = str(seed)
            rows.append(row)
    return rows, missing


def summarize_rows(
    rows: list[dict[str, str]],
    *,
    baseline_avg_total: float | None,
    seeds: list[int],
    missing: list[str],
) -> dict[str, object]:
    final_values = [v for v in (as_float(row.get("calibrated_avg_total")) for row in rows) if v is not None]
    delta_values = [v for v in (as_float(row.get("delta_vs_faiss")) for row in rows) if v is not None]
    val_values = [v for v in (as_float(row.get("best_val_avg_total")) for row in rows) if v is not None]
    r1_t2i_values = [v for v in (as_float(row.get("calibrated_r1_t2i")) for row in rows) if v is not None]
    r1_i2t_values = [v for v in (as_float(row.get("calibrated_r1_i2t")) for row in rows) if v is not None]
    best_epochs = [v for v in (as_float(row.get("best_epoch")) for row in rows) if v is not None]

    status = "complete" if len(rows) == len(seeds) and not missing else "missing"
    return {
        "status": status,
        "n": len(rows),
        "seeds_expected": " ".join(str(seed) for seed in seeds),
        "seeds_found": " ".join(row["seed"] for row in rows),
        "baseline_avg_total": fmt(baseline_avg_total),
        "calibrated_avg_mean": fmt(mean(final_values)),
        "calibrated_avg_std": fmt(stdev(final_values)),
        "delta_mean": fmt(mean(delta_values)),
        "delta_std": fmt(stdev(delta_values)),
        "best_val_avg_mean": fmt(mean(val_values)),
        "r1_t2i_mean": fmt(mean(r1_t2i_values)),
        "r1_t2i_std": fmt(stdev(r1_t2i_values)),
        "r1_i2t_mean": fmt(mean(r1_i2t_values)),
        "r1_i2t_std": fmt(stdev(r1_i2t_values)),
        "best_epoch_mean": fmt(mean(best_epochs), digits=2),
        "missing_paths": " | ".join(missing),
    }


def collect_component(args: argparse.Namespace, baseline_row: dict[str, str] | None) -> list[dict[str, object]]:
    baseline_avg = as_float(baseline_row.get("avg_total")) if baseline_row else None
    rows: list[dict[str, object]] = []

    for order, spec in enumerate(COMPONENT_VARIANTS, start=1):
        source = spec["source"]
        if source == "faiss":
            summary = {
                "status": "complete" if baseline_avg is not None else "missing",
                "n": 1 if baseline_avg is not None else 0,
                "seeds_expected": "-",
                "seeds_found": "-",
                "baseline_avg_total": fmt(baseline_avg),
                "calibrated_avg_mean": fmt(baseline_avg),
                "calibrated_avg_std": fmt(0.0 if baseline_avg is not None else None),
                "delta_mean": fmt(0.0 if baseline_avg is not None else None),
                "delta_std": fmt(0.0 if baseline_avg is not None else None),
                "best_val_avg_mean": "",
                "r1_t2i_mean": fmt(as_float(baseline_row.get("r1_t2i")) if baseline_row else None),
                "r1_t2i_std": "",
                "r1_i2t_mean": fmt(as_float(baseline_row.get("r1_i2t")) if baseline_row else None),
                "r1_i2t_std": "",
                "best_epoch_mean": "",
                "missing_paths": "" if baseline_avg is not None else str(Path(args.faiss_baseline_dir) / f"{args.task}_faiss_results.csv"),
            }
        elif source == "locked":
            loaded, missing = load_comparison_rows(args, source="locked")
            summary = summarize_rows(loaded, baseline_avg_total=baseline_avg, seeds=args.seeds, missing=missing)
        else:
            loaded, missing = load_comparison_rows(
                args,
                source="supplementary",
                group="component_ablation",
                variant=str(spec["variant"]),
            )
            summary = summarize_rows(loaded, baseline_avg_total=baseline_avg, seeds=args.seeds, missing=missing)

        rows.append(
            {
                "table": "component_ablation",
                "order": order,
                "row_id": spec["row_id"],
                "display_name": spec["display_name"],
                "task": args.task,
                "baseline_type": args.baseline_type,
                "M": args.M,
                "Ks": args.Ks,
                "bits": args.M * int(math.log2(args.Ks)),
                "rec_weight": spec["rec_weight"],
                "cross_rec_weight": spec["cross_rec_weight"],
                "qcl_weight": spec["qcl_weight"],
                "cl_weight": spec["cl_weight"],
                "teacher_rank_weight": spec["teacher_rank_weight"],
                "teacher_topk": spec["teacher_topk"],
                **summary,
            }
        )
    return rows


def collect_sensitivity(args: argparse.Namespace, baseline_row: dict[str, str] | None) -> list[dict[str, object]]:
    baseline_avg = as_float(baseline_row.get("avg_total")) if baseline_row else None
    rows: list[dict[str, object]] = []
    variants = list(SENSITIVITY_VARIANTS)
    if args.include_extended_sensitivity:
        variants.extend(EXTENDED_SENSITIVITY_VARIANTS)

    factor_order = {"qcl_weight": 0, "teacher_rank_weight": 1, "teacher_topk": 2}
    variants.sort(key=lambda spec: (factor_order.get(str(spec["factor"]), 99), float(spec["value"])))

    for order, spec in enumerate(variants, start=1):
        if spec["source"] == "locked":
            loaded, missing = load_comparison_rows(args, source="locked")
        else:
            loaded, missing = load_comparison_rows(
                args,
                source="supplementary",
                group="hyperparam_sensitivity",
                variant=str(spec["variant"]),
            )
        summary = summarize_rows(loaded, baseline_avg_total=baseline_avg, seeds=args.seeds, missing=missing)
        rows.append(
            {
                "table": "hyperparameter_sensitivity",
                "order": order,
                "factor": spec["factor"],
                "value": spec["value"],
                "variant": spec["variant"],
                "task": args.task,
                "baseline_type": args.baseline_type,
                "M": args.M,
                "Ks": args.Ks,
                "bits": args.M * int(math.log2(args.Ks)),
                **summary,
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    baseline_row = load_faiss_row(args)
    component_rows = collect_component(args, baseline_row)
    sensitivity_rows = collect_sensitivity(args, baseline_row)

    output_dir = Path(args.output_dir)
    write_csv(output_dir / "component_ablation.csv", component_rows)
    write_json(output_dir / "component_ablation.json", component_rows)
    write_csv(output_dir / "hyperparameter_sensitivity.csv", sensitivity_rows)
    write_json(output_dir / "hyperparameter_sensitivity.json", sensitivity_rows)

    all_rows = component_rows + sensitivity_rows
    missing = [row for row in all_rows if row.get("status") != "complete"]
    manifest = {
        "output_dir": str(output_dir),
        "task": args.task,
        "baseline_type": args.baseline_type,
        "M": args.M,
        "Ks": args.Ks,
        "seeds": args.seeds,
        "component_rows": len(component_rows),
        "sensitivity_rows": len(sensitivity_rows),
        "missing_rows": len(missing),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))

    if args.strict and missing:
        missing_names = ", ".join(str(row.get("row_id") or row.get("variant")) for row in missing)
        raise SystemExit(f"missing expected result rows: {missing_names}")


if __name__ == "__main__":
    main()

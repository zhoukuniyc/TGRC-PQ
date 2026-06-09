from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate locked main-table seed summaries into mean/std rows.")
    parser.add_argument("--summary-root", default="runs/locked_main_table/summary")
    parser.add_argument("--output-dir", default="runs/locked_main_table/summary")
    parser.add_argument("--baseline-types", nargs="+", default=["pq", "opq", "rq"], choices=["pq", "opq", "rq"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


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


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def stdev(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.stdev(values) if len(values) > 1 else 0.0


def fmt(value: float | None, digits: int = 6) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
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


def main() -> None:
    args = parse_args()
    summary_root = Path(args.summary_root)
    grouped: dict[tuple[str, str, int, int], list[dict[str, str]]] = {}
    missing: list[str] = []

    for baseline_type in args.baseline_types:
        for seed in args.seeds:
            path = summary_root / baseline_type / f"seed_{seed}" / f"{baseline_type}_main_table_comparison.csv"
            rows = read_rows(path)
            if not rows:
                missing.append(str(path))
            for row in rows:
                row = dict(row)
                row["seed"] = str(seed)
                key = (baseline_type, row["task"], int(row["M"]), int(row["Ks"]))
                grouped.setdefault(key, []).append(row)

    out_rows: list[dict[str, object]] = []
    task_order = {"f30k": 0, "coco": 1, "open": 2}
    baseline_order = {"pq": 0, "opq": 1, "rq": 2}
    numeric_fields = [
        "faiss_avg_total",
        "calibrated_avg_total",
        "delta_vs_faiss",
        "faiss_r1_t2i",
        "faiss_r1_i2t",
        "calibrated_r1_t2i",
        "calibrated_r1_i2t",
        "best_epoch",
        "best_val_avg_total",
    ]

    for key, rows in sorted(
        grouped.items(),
        key=lambda item: (
            baseline_order[item[0][0]],
            task_order.get(item[0][1], 99),
            item[0][2],
            item[0][3],
        ),
    ):
        baseline_type, task, m, ks = key
        first = rows[0]
        out: dict[str, object] = {
            "baseline_type": baseline_type,
            "task": task,
            "M": m,
            "Ks": ks,
            "bits": first.get("bits", ""),
            "faiss_method": first.get("faiss_method", ""),
            "calibrated_method": first.get("calibrated_method", ""),
            "n": len(rows),
            "seeds_found": " ".join(row["seed"] for row in rows),
            "status": "complete" if len(rows) == len(args.seeds) else "missing",
        }
        for field in numeric_fields:
            values = [value for value in (as_float(row.get(field)) for row in rows) if value is not None]
            out[f"{field}_mean"] = fmt(mean(values))
            out[f"{field}_std"] = fmt(stdev(values))
        out_rows.append(out)

    output_dir = Path(args.output_dir)
    write_csv(output_dir / "locked_main_table_aggregate.csv", out_rows)
    (output_dir / "locked_main_table_aggregate.json").write_text(
        json.dumps(out_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    manifest = {
        "output_dir": str(output_dir),
        "rows": len(out_rows),
        "missing_files": missing,
        "baseline_types": args.baseline_types,
        "seeds": args.seeds,
    }
    (output_dir / "locked_main_table_aggregate_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

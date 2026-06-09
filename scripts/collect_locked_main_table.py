from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect locked main-table outputs for a chosen Faiss baseline type.")
    parser.add_argument("--faiss-dir", default="runs/faiss_baseline")
    parser.add_argument("--calibrated-dir", default="runs/locked_main_table/calibrated")
    parser.add_argument("--output-dir", default="runs/locked_main_table/summary")
    parser.add_argument("--baseline-type", choices=["pq", "opq", "rq"], default="rq")
    parser.add_argument("--tasks", nargs="+", default=["f30k", "coco", "open"])
    parser.add_argument("--ms", nargs="+", type=int, default=[2, 4, 8])
    parser.add_argument("--ks", nargs="+", type=int, default=[256])
    return parser.parse_args()


def faiss_method_name(baseline_type: str) -> str:
    return {
        "pq": "PQ(Faiss)",
        "opq": "OPQ(Faiss)",
        "rq": "RQ(Faiss)",
    }[baseline_type]


def load_jsonl_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def latest_faiss_match(rows: list[dict], *, task: str, m: int, ks: int, method: str) -> dict | None:
    matches = [
        row
        for row in rows
        if row.get("task") == task
        and row.get("M") == m
        and row.get("Ks") == ks
        and row.get("method") == method
    ]
    return matches[-1] if matches else None


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    if not rows:
        path.with_suffix(".csv").write_text("", encoding="utf-8")
        return

    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def result_stem(task: str, baseline_type: str) -> str:
    if baseline_type == "pq":
        return f"{task}_decoder_calibrator"
    return f"{task}_{baseline_type}_decoder_calibrator"


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    faiss_method = faiss_method_name(args.baseline_type)

    faiss_task_rows: dict[str, list[dict]] = {}
    for task in args.tasks:
        faiss_task_rows[task] = load_jsonl_rows(Path(args.faiss_dir) / f"{task}_faiss_results.jsonl")

    faiss_rows: list[dict] = []
    calibrated_rows: list[dict] = []
    comparison_rows: list[dict] = []

    for task in args.tasks:
        for m in args.ms:
            for ks in args.ks:
                faiss_row = latest_faiss_match(
                    faiss_task_rows[task],
                    task=task,
                    m=m,
                    ks=ks,
                    method=faiss_method,
                )
                calib_jsonl = (
                    Path(args.calibrated_dir)
                    / f"{task}_{args.baseline_type}_M{m}_Ks{ks}"
                    / "logs"
                    / f"{result_stem(task, args.baseline_type)}.jsonl"
                )
                calib_rows = load_jsonl_rows(calib_jsonl)
                calib_row = calib_rows[-1] if calib_rows else None

                if faiss_row:
                    faiss_rows.append(faiss_row)
                if calib_row:
                    calibrated_rows.append(calib_row)

                if faiss_row and calib_row:
                    comparison_rows.append(
                        {
                            "task": task,
                            "baseline_type": args.baseline_type,
                            "M": m,
                            "Ks": ks,
                            "bits": faiss_row["bits"],
                            "faiss_method": faiss_row["method"],
                            "calibrated_method": calib_row["method"],
                            "faiss_avg_total": faiss_row["avg_total"],
                            "calibrated_avg_total": calib_row["final_avg_total"],
                            "delta_vs_faiss": calib_row["final_avg_total"] - faiss_row["avg_total"],
                            "faiss_r1_t2i": faiss_row["r1_t2i"],
                            "faiss_r1_i2t": faiss_row["r1_i2t"],
                            "calibrated_r1_t2i": calib_row["final_r1_t2i"],
                            "calibrated_r1_i2t": calib_row["final_r1_i2t"],
                            "best_epoch": calib_row["best_epoch"],
                            "best_val_avg_total": calib_row["best_val_avg_total"],
                            "best_model_path": calib_row["best_model_path"],
                        }
                    )

    write_rows(out_dir / f"{args.baseline_type}_faiss_baselines", faiss_rows)
    write_rows(out_dir / f"{args.baseline_type}_calibrated_results", calibrated_rows)
    write_rows(out_dir / f"{args.baseline_type}_main_table_comparison", comparison_rows)
    print(
        json.dumps(
            {
                "output_dir": str(out_dir),
                "baseline_type": args.baseline_type,
                "rows": len(comparison_rows),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

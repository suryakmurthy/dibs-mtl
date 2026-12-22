"""Rerun the two NYUv2 Table 2 methods and audit Δm against the printed STL row."""

import argparse
import csv
import json
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean


EXPERIMENT_DIR = Path(__file__).resolve().parent
METHODS = {"dbmtl": "DB-MTL", "dibsmtl_multi_step": "10-step DiBS-MTL"}

# Table 2 column order. Convert trainer fractions to percentages where indicated.
# Each entry is (trainer metric, CSV column, scale, relative-drop sign).
METRICS = (
    ("mean iou", "miou_pct", 100, -1),
    ("pix acc", "pixel_accuracy_pct", 100, -1),
    ("abs err", "depth_abs_error", 1, 1),
    ("rel err", "depth_rel_error", 1, 1),
    ("median", "normal_median_deg", 1, 1),
    ("mean", "normal_mean_deg", 1, 1),
    ("<30", "normal_lt30_pct", 100, -1),
    ("<22.5", "normal_lt22_5_pct", 100, -1),
    ("<11.25", "normal_lt11_25_pct", 100, -1),
)
TABLE2_STL = (38.30, 63.76, 0.68, 0.28, 19.21, 25.01, 69.15, 57.20, 30.14)
PRINTED_ROWS = {
    "dbmtl": ((40.10, 66.21, 0.5233, 0.2066, 19.80, 25.23, 68.46, 56.10, 29.05), 0.30),
    "dibsmtl_multi_step": ((41.33, 67.09, 0.5381, 0.2260, 19.77, 25.06, 68.67, 56.12, 29.02), -4.74),
}
METRIC_COLUMNS = tuple(column for _, column, _, _ in METRICS)


def table2_delta(metrics):
    return 100 * mean(
        sign * (value - stl) / stl
        for value, stl, (_, _, _, sign) in zip(metrics, TABLE2_STL, METRICS)
    )


def audit_table():
    print("Method                Printed Δm   Recomputed Δm   Difference (pp)")
    for method, (metrics, reported) in PRINTED_ROWS.items():
        delta = table2_delta(metrics)
        print(f"{METHODS[method]:<22}{reported:>+8.2f}%{delta:>14.2f}%{delta - reported:>17.2f}")


def check_dataset(path, parser):
    for split in ("train", "val", "test"):
        for data_type in ("image", "label", "depth", "normal"):
            folder = path / split / data_type
            if not any(folder.glob("*.npy")):
                parser.error(f"expected preprocessed .npy files in {folder}")


def trainer_command(args, method, seed, run_dir):
    command = [
        sys.executable, "-u", "trainer.py",
        "--gradient_method", method, "--loss_method", "ls",
        "--data-path", str(args.data_path), "--model", "mtan", "--apply-augmentation", "true",
        "--lr", "0.0001", "--batch-size", "2", "--n-epochs", str(args.epochs),
        "--seed", str(seed), "--gpu", str(args.gpu), "--log-dir", str(run_dir),
        "--results-json", str(run_dir / "result.json"),
    ]
    if method == "dibsmtl_multi_step":
        command.extend(["--dibs-steps", "10"])
    return command


def run_seed(args, method, seed):
    run_dir = args.output_dir / method / f"seed_{seed}"
    command = trainer_command(args, method, seed, run_dir)
    if args.dry_run:
        print(shlex.join(command))
        return None

    run_dir.mkdir(parents=True)
    (run_dir / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    log = run_dir / "console.log"
    print(f"Running {METHODS[method]} with seed {seed}. Log at {log}", flush=True)
    with log.open("w") as output:
        process = subprocess.run(command, cwd=EXPERIMENT_DIR, stdout=output, stderr=subprocess.STDOUT)
    if process.returncode:
        raise SystemExit(f"Training exited with code {process.returncode}. See {log}")

    result = json.loads((run_dir / "result.json").read_text())
    metrics = [result["test_metrics"][key] * scale for key, _, scale, _ in METRICS]
    return {
        "method": METHODS[method],
        "seed": seed,
        "selected_epoch": result["epoch"],
        "validation_delta_m_trainer_pct": result["validation_delta_m"],
        **dict(zip(METRIC_COLUMNS, metrics)),
        "test_delta_m_trainer_pct": result["test_delta_m"],
        "test_delta_m_table2_pct": table2_delta(metrics),
    }


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-table", action="store_true", help="recompute Δm from the printed rows and exit")
    parser.add_argument("--dry-run", action="store_true", help="print training commands and exit")
    parser.add_argument("--data-path", type=Path, default=EXPERIMENT_DIR / "dataset")
    parser.add_argument("--output-dir", type=Path, help="new directory for logs and results")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 7, 42])
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    if args.audit_table:
        audit_table()
        return
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.methods)) != len(args.methods):
        parser.error("--seeds and --methods must not contain duplicates")

    args.data_path = args.data_path.expanduser().resolve()
    output_dir = args.output_dir or Path(f"nyuv2-rerun-{datetime.now():%Y%m%d-%H%M%S}")
    args.output_dir = output_dir.expanduser().resolve()
    if args.dry_run:
        print(f"Trainer working directory: {EXPERIMENT_DIR}")
    else:
        check_dataset(args.data_path, parser)
        try:
            args.output_dir.mkdir(parents=True)
        except FileExistsError:
            parser.error(f"output directory already exists: {args.output_dir}")

    rows = []
    summary = []
    for method in args.methods:
        method_rows = [run_seed(args, method, seed) for seed in args.seeds]
        if args.dry_run:
            continue
        rows.extend(method_rows)
        metrics = {column: mean(row[column] for row in method_rows) for column in METRIC_COLUMNS}
        row = {
            "method": METHODS[method],
            "n_seeds": len(method_rows),
            **metrics,
            "test_delta_m_trainer_pct": mean(row["test_delta_m_trainer_pct"] for row in method_rows),
            "test_delta_m_table2_pct": table2_delta(metrics.values()),
        }
        summary.append(row)
        print(f"{row['method']}  Table 2 STL Δm = {row['test_delta_m_table2_pct']:+.4f}%", flush=True)

    if not args.dry_run:
        write_csv(args.output_dir / "per_seed.csv", rows)
        write_csv(args.output_dir / "summary.csv", summary)
        print(f"Results written to {args.output_dir}")


if __name__ == "__main__":
    main()

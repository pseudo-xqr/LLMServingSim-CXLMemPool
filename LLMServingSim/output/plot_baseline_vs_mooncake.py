#!/usr/bin/env python3
import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


FNAME_RE = re.compile(r"^ece511-(\d+)-(baseline|mooncake|mooncake-cxl)\.csv$")


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    rows = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def aggregate(values: list[float], agg: str) -> float:
    if not values:
        return float("nan")
    arr = np.array(values, dtype=float)
    if agg == "mean":
        return float(np.mean(arr))
    if agg == "median":
        return float(np.median(arr))
    if agg == "p95":
        return float(np.percentile(arr, 95))
    if agg == "p99":
        return float(np.percentile(arr, 99))
    raise ValueError(f"Unsupported aggregation: {agg}")


def metric_values(rows: list[dict[str, str]], metric: str) -> list[float]:
    metric = metric.upper()
    if metric == "TPS":
        min_arrival = None
        max_end = None
        total_gen_tokens = 0.0
        for row in rows:
            try:
                arrival = float(row.get("arrival", ""))
                end_time = float(row.get("end_time", ""))
                input_len = float(row.get("input", ""))
                output_len = float(row.get("output", ""))
            except ValueError:
                continue
            min_arrival = arrival if min_arrival is None else min(min_arrival, arrival)
            max_end = end_time if max_end is None else max(max_end, end_time)
            total_gen_tokens += max(output_len - input_len, 0.0)
        if min_arrival is None or max_end is None or max_end <= min_arrival:
            return []
        elapsed_s = (max_end - min_arrival) / 1_000_000_000.0
        return [total_gen_tokens / elapsed_s]

    vals = []
    for row in rows:
        raw = row.get(metric, "")
        if not raw:
            continue
        try:
            vals.append(float(raw))
        except ValueError:
            continue
    return vals


def to_ms(v: float) -> float:
    return v / 1_000_000.0


def plot_metric(input_dir: Path, metric: str, agg: str) -> Path:
    grouped: dict[int, dict[str, Path]] = {}
    for p in input_dir.glob("*.csv"):
        m = FNAME_RE.match(p.name)
        if not m:
            continue
        n = int(m.group(1))
        kind = m.group(2)
        grouped.setdefault(n, {})[kind] = p

    req_sizes = sorted(k for k, v in grouped.items() if "baseline" in v and "mooncake" in v)
    if not req_sizes:
        raise RuntimeError(f"No paired ece511-<N>-baseline/mooncake files in {input_dir}")

    has_cxl = any("mooncake-cxl" in grouped[n] for n in req_sizes)
    baseline = []
    mooncake = []
    mooncake_cxl = []
    for n in req_sizes:
        b_rows = read_rows(grouped[n]["baseline"])
        m_rows = read_rows(grouped[n]["mooncake"])
        b = aggregate(metric_values(b_rows, metric), agg)
        m = aggregate(metric_values(m_rows, metric), agg)
        c = float("nan")
        if "mooncake-cxl" in grouped[n]:
            c_rows = read_rows(grouped[n]["mooncake-cxl"])
            c = aggregate(metric_values(c_rows, metric), agg)
        if metric.upper() == "TPS":
            baseline.append(b)
            mooncake.append(m)
            mooncake_cxl.append(c)
        else:
            baseline.append(to_ms(b))
            mooncake.append(to_ms(m))
            mooncake_cxl.append(to_ms(c))

    x = np.arange(len(req_sizes))
    width = 0.26 if has_cxl else 0.36
    fig, ax = plt.subplots(figsize=(10, 5.5))
    if has_cxl:
        bars_b = ax.bar(x - width, baseline, width, label="Baseline", color="#4C78A8")
        bars_m = ax.bar(x, mooncake, width, label="Mooncake", color="#F58518")
        bars_c = ax.bar(x + width, mooncake_cxl, width, label="Mooncake-CXL", color="#54A24B")
    else:
        bars_b = ax.bar(x - width / 2, baseline, width, label="Baseline", color="#4C78A8")
        bars_m = ax.bar(x + width / 2, mooncake, width, label="Mooncake", color="#F58518")
        bars_c = []
    ax.set_xlabel("Request Size")
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in req_sizes])
    if metric.upper() == "TPS":
        ax.set_ylabel("TPS [tokens/s]")
        out = input_dir / ("baseline_vs_mooncake_cxl_TPS.png" if has_cxl else "baseline_vs_mooncake_TPS.png")
        ax.set_title("Baseline vs Mooncake (and CXL): TPS" if has_cxl else "Baseline vs Mooncake: TPS")
    else:
        ax.set_ylabel(f"{metric} ({agg}) [ms]")
        out = input_dir / (
            f"baseline_vs_mooncake_cxl_{metric.upper()}_{agg}.png"
            if has_cxl else
            f"baseline_vs_mooncake_{metric.upper()}_{agg}.png"
        )
        ax.set_title(
            f"Baseline vs Mooncake (and CXL): {metric.upper()} ({agg})"
            if has_cxl else
            f"Baseline vs Mooncake: {metric.upper()} ({agg})"
        )
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bars in (bars_b, bars_m, bars_c):
        for b in bars:
            h = b.get_height()
            if math.isnan(h):
                continue
            ax.annotate(f"{h:.2f}", xy=(b.get_x() + b.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    fig.savefig(out.resolve(), dpi=200)
    return out.resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot baseline vs mooncake bar charts.")
    parser.add_argument("--input-dir", type=Path,
                        default=Path(__file__).resolve().parent / "ece511")
    parser.add_argument("--metric", type=str, default="TTFT",
                        choices=["TTFT", "TPOT", "latency", "queuing_delay", "TPS"])
    parser.add_argument("--agg", type=str, default="mean",
                        choices=["mean", "median", "p95", "p99"])
    parser.add_argument("--single", action="store_true",
                        help="Generate only one chart from --metric/--agg")
    args = parser.parse_args()

    in_dir = args.input_dir.resolve()
    if not args.single:
        p1 = plot_metric(in_dir, "TTFT", "mean")
        p2 = plot_metric(in_dir, "TPOT", "mean")
        p3 = plot_metric(in_dir, "TPS", "mean")
        print(f"Saved chart: {p1}")
        print(f"Saved chart: {p2}")
        print(f"Saved chart: {p3}")
    else:
        out = plot_metric(in_dir, args.metric, args.agg)
        print(f"Saved chart: {out}")


if __name__ == "__main__":
    main()

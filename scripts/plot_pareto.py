import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt


def load_summary_files(summary_dir):
    rows = []
    for fn in os.listdir(summary_dir):
        if fn.endswith("_summary.json"):
            path = os.path.join(summary_dir, fn)
            with open(path, "r", encoding="utf-8") as f:
                row = json.load(f)
                row["_source_file"] = fn
                rows.append(row)
    return rows


def is_pareto_efficient(points):
    """
    points: list of (latency, em)
    latency 越小越好
    em 越大越好
    """
    efficient = []
    for i, (x1, y1) in enumerate(points):
        dominated = False
        for j, (x2, y2) in enumerate(points):
            if i == j:
                continue
            if x2 <= x1 and y2 >= y1 and (x2 < x1 or y2 > y1):
                dominated = True
                break
        efficient.append(not dominated)
    return efficient


def mode_short(mode):
    mapping = {
        "baseline": "base",
        "early_exit_only": "exit",
        "token_budget_only": "budget",
        "full_system": "full",
    }
    return mapping.get(mode, mode)


def make_label(row):
    mode = mode_short(row.get("mode", "unk"))
    max_k = row.get("max_k", row.get("override_max_k", None))
    min_k = row.get("min_k", row.get("override_min_k", None))
    budget = row.get("budget", row.get("override_budget", row.get("avg_prompt_tokens", None)))

    parts = [mode]
    if max_k is not None:
        parts.append(f"K{max_k}")
    if min_k is not None:
        parts.append(f"m{min_k}")
    if budget is not None:
        try:
            parts.append(f"B{int(budget)}")
        except:
            pass
    return "-".join(parts)


def get_budget_bucket(row):
    # 优先读取 sweep 中显式 budget
    budget = row.get("budget", row.get("override_budget", None))
    if budget is None:
        # 退化用 avg_prompt_tokens 做粗分类
        budget = row.get("avg_prompt_tokens", 0)

    if budget <= 240:
        return "small"
    elif budget <= 340:
        return "medium"
    else:
        return "large"


def plot_pareto(rows, out_path):
    if not rows:
        raise ValueError("No summary rows found.")

    # 用 mode 区分 marker
    mode_to_marker = {
        "baseline": "o",
        "early_exit_only": "s",
        "token_budget_only": "^",
        "full_system": "D",
    }

    # 用 budget 区分颜色
    budget_to_color = {
        "small": "tab:blue",
        "medium": "tab:orange",
        "large": "tab:green",
    }

    points = [(r["avg_latency"], r["em"]) for r in rows]
    pareto_mask = is_pareto_efficient(points)

    # 坐标范围自动 zoom
    latencies = [p[0] for p in points]
    ems = [p[1] for p in points]
    x_min, x_max = min(latencies), max(latencies)
    y_min, y_max = min(ems), max(ems)
    x_pad = max(0.015, (x_max - x_min) * 0.15)
    y_pad = max(0.005, (y_max - y_min) * 0.20)

    plt.figure(figsize=(9, 6.5))

    # 先画所有点：按 mode 分组
    plotted_legend = set()
    for row, keep in zip(rows, pareto_mask):
        x = row["avg_latency"]
        y = row["em"]
        mode = row.get("mode", "unknown")
        marker = mode_to_marker.get(mode, "o")
        budget_bucket = get_budget_bucket(row)
        color = budget_to_color[budget_bucket]

        label = None
        legend_key = (mode, budget_bucket)
        if legend_key not in plotted_legend:
            label = f"{mode_short(mode)} / {budget_bucket}"
            plotted_legend.add(legend_key)

        # 普通点透明一点
        if keep:
            plt.scatter(x, y, marker=marker, s=90, color=color, edgecolors="black", linewidths=0.7, label=label, zorder=3)
        else:
            plt.scatter(x, y, marker=marker, s=55, color=color, alpha=0.55, label=label, zorder=2)

    # 画 Pareto frontier
    pareto_rows = [r for r, keep in zip(rows, pareto_mask) if keep]
    pareto_rows = sorted(pareto_rows, key=lambda r: r["avg_latency"])
    if len(pareto_rows) >= 2:
        xs = [r["avg_latency"] for r in pareto_rows]
        ys = [r["em"] for r in pareto_rows]
        plt.plot(xs, ys, linestyle="--", linewidth=1.5, color="black", zorder=1)

    # 只给 Pareto 点打标签
    for row in pareto_rows:
        x = row["avg_latency"]
        y = row["em"]
        text = make_label(row)
        plt.annotate(
            text,
            (x, y),
            xytext=(6, 7),
            textcoords="offset points",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.15", alpha=0.12)
        )

    plt.xlim(x_min - x_pad, x_max + x_pad)
    plt.ylim(y_min - y_pad, y_max + y_pad)

    plt.xlabel("Average Latency (s)")
    plt.ylabel("EM")
    plt.title("Pareto Frontier: Quality vs Latency")
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=8, ncol=2, frameon=True)
    plt.tight_layout()

    plt.savefig(out_path, dpi=220)
    pdf_path = str(Path(out_path).with_suffix(".pdf"))
    plt.savefig(pdf_path)
    plt.close()

    print("Saved:", out_path)
    print("Saved:", pdf_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = load_summary_files(args.summary_dir)
    plot_pareto(rows, args.out)


if __name__ == "__main__":
    main()
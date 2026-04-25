
import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_answer(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    s = " ".join(s.split())
    return s


def exact_match(pred: str, gold: str) -> int:
    return int(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred: str, gold: str) -> float:
    pred_tokens = normalize_answer(pred).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    pred_counts = {}
    gold_counts = {}
    for t in pred_tokens:
        pred_counts[t] = pred_counts.get(t, 0) + 1
    for t in gold_tokens:
        gold_counts[t] = gold_counts.get(t, 0) + 1

    common = 0
    for t, c in pred_counts.items():
        common += min(c, gold_counts.get(t, 0))

    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def percentile(values, p):
    if not values:
        return float("nan")
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    rank = (len(values) - 1) * p
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return values[lo]
    frac = rank - lo
    return values[lo] * (1 - frac) + values[hi] * frac


def summarize(rows, mode_name):
    n = len(rows)
    ems = []
    f1s = []
    latencies = []
    k_used = []
    prompt_tokens = []
    evidence_tokens = []
    output_tokens = []

    for row in rows:
        pred = row.get("prediction", "")
        gold = row.get("gold_answer", "")
        ems.append(exact_match(pred, gold))
        f1s.append(f1_score(pred, gold))
        m = row.get("metrics", {})
        latencies.append(float(m.get("total_latency", 0.0)))
        k_used.append(float(m.get("k_used", 0.0)))
        prompt_tokens.append(float(m.get("prompt_tokens", 0.0)))
        evidence_tokens.append(float(m.get("evidence_tokens", 0.0)))
        output_tokens.append(float(m.get("output_tokens", 0.0)))

    return {
        "mode": mode_name,
        "n": n,
        "em": mean(ems) if ems else float("nan"),
        "f1": mean(f1s) if f1s else float("nan"),
        "avg_latency_s": mean(latencies) if latencies else float("nan"),
        "p50_latency_s": percentile(latencies, 0.50),
        "p95_latency_s": percentile(latencies, 0.95),
        "avg_k_used": mean(k_used) if k_used else float("nan"),
        "avg_prompt_tokens": mean(prompt_tokens) if prompt_tokens else float("nan"),
        "avg_evidence_tokens": mean(evidence_tokens) if evidence_tokens else float("nan"),
        "avg_output_tokens": mean(output_tokens) if output_tokens else float("nan"),
    }


def save_summary_tsv(summary_rows, out_path):
    columns = [
        "mode", "n", "em", "f1",
        "avg_latency_s", "p50_latency_s", "p95_latency_s",
        "avg_k_used", "avg_prompt_tokens", "avg_evidence_tokens", "avg_output_tokens"
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\t".join(columns) + "\n")
        for row in summary_rows:
            vals = []
            for c in columns:
                v = row[c]
                if isinstance(v, float):
                    vals.append(f"{v:.4f}")
                else:
                    vals.append(str(v))
            f.write("\t".join(vals) + "\n")


def add_table(ax, summary_rows):
    ax.axis("off")
    col_labels = ["System", "EM", "F1", "Avg Lat (s)", "P95 Lat (s)", "Avg k", "Prompt toks"]
    cell_text = []
    for r in summary_rows:
        cell_text.append([
            r["mode"],
            f'{r["em"]:.3f}',
            f'{r["f1"]:.3f}',
            f'{r["avg_latency_s"]:.3f}',
            f'{r["p95_latency_s"]:.3f}',
            f'{r["avg_k_used"]:.2f}',
            f'{r["avg_prompt_tokens"]:.1f}',
        ])
    table = ax.table(cellText=cell_text, colLabels=col_labels, loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)
    ax.set_title("Summary Metrics", fontsize=12, pad=8)


def add_tradeoff_plot(ax, summary_rows, quality_key="em", latency_key="avg_latency_s"):
    x = [r[latency_key] for r in summary_rows]
    y = [r[quality_key] for r in summary_rows]
    labels = [r["mode"] for r in summary_rows]
    ax.scatter(x, y, s=80)
    for xi, yi, label in zip(x, y, labels):
        ax.annotate(label, (xi, yi), xytext=(6, 6), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Average latency (s)")
    ax.set_ylabel(quality_key.upper())
    ax.set_title(f"Quality-Latency Tradeoff ({quality_key.upper()} vs Avg Latency)", fontsize=12)
    ax.grid(True, alpha=0.3)


def add_efficiency_plot(ax, summary_rows):
    x = [r["avg_prompt_tokens"] for r in summary_rows]
    y = [r["em"] for r in summary_rows]
    labels = [r["mode"] for r in summary_rows]
    ax.scatter(x, y, s=80)
    for xi, yi, label in zip(x, y, labels):
        ax.annotate(label, (xi, yi), xytext=(6, 6), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Average prompt tokens")
    ax.set_ylabel("EM")
    ax.set_title("Quality-Token Tradeoff", fontsize=12)
    ax.grid(True, alpha=0.3)


def add_text_box(ax, summary_rows):
    ax.axis("off")
    if not summary_rows:
        return

    best_quality = max(summary_rows, key=lambda r: r["em"])
    best_latency = min(summary_rows, key=lambda r: r["avg_latency_s"])
    best_tokens = min(summary_rows, key=lambda r: r["avg_prompt_tokens"])

    baseline = next((r for r in summary_rows if r["mode"] == "baseline"), None)
    full = next((r for r in summary_rows if r["mode"] == "full_system"), None)

    lines = [
        "Automatic Findings",
        f"• Best EM: {best_quality['mode']} ({best_quality['em']:.3f})",
        f"• Lowest avg latency: {best_latency['mode']} ({best_latency['avg_latency_s']:.3f}s)",
        f"• Fewest prompt tokens: {best_tokens['mode']} ({best_tokens['avg_prompt_tokens']:.1f})",
    ]

    if baseline and full:
        em_delta = full["em"] - baseline["em"]
        lat_delta_pct = (full["avg_latency_s"] - baseline["avg_latency_s"]) / baseline["avg_latency_s"] * 100 if baseline["avg_latency_s"] else float("nan")
        tok_delta_pct = (full["avg_prompt_tokens"] - baseline["avg_prompt_tokens"]) / baseline["avg_prompt_tokens"] * 100 if baseline["avg_prompt_tokens"] else float("nan")
        k_delta_pct = (full["avg_k_used"] - baseline["avg_k_used"]) / baseline["avg_k_used"] * 100 if baseline["avg_k_used"] else float("nan")
        lines.extend([
            "",
            "Baseline vs Full System",
            f"• EM change: {em_delta:+.3f}",
            f"• Avg latency change: {lat_delta_pct:+.1f}%",
            f"• Prompt token change: {tok_delta_pct:+.1f}%",
            f"• Avg k change: {k_delta_pct:+.1f}%",
        ])

    text = "\n".join(lines)
    ax.text(
        0.02, 0.98, text, va="top", ha="left", fontsize=11,
        bbox=dict(boxstyle="round,pad=0.5", alpha=0.12)
    )


def make_report(summary_rows, out_png, out_pdf=None, title="RAG Ablation Report"):
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle(title, fontsize=16, y=0.98)

    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0], hspace=0.35, wspace=0.25)

    ax_table = fig.add_subplot(gs[0, 0])
    ax_tradeoff = fig.add_subplot(gs[0, 1])
    ax_tokens = fig.add_subplot(gs[1, 0])
    ax_text = fig.add_subplot(gs[1, 1])

    add_table(ax_table, summary_rows)
    add_tradeoff_plot(ax_tradeoff, summary_rows, quality_key="em", latency_key="avg_latency_s")
    add_efficiency_plot(ax_tokens, summary_rows)
    add_text_box(ax_text, summary_rows)

    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    if out_pdf:
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare RAG ablation result files and generate a one-page report.")
    parser.add_argument("--baseline", help="Path to baseline JSONL")
    parser.add_argument("--early-exit-only", dest="early_exit_only", help="Path to early_exit_only JSONL")
    parser.add_argument("--token-budget-only", dest="token_budget_only", help="Path to token_budget_only JSONL")
    parser.add_argument("--full-system", dest="full_system", help="Path to full_system JSONL")
    parser.add_argument("--out-dir", required=True, help="Output directory for summary/report")
    parser.add_argument("--title", default="RAG Ablation Report", help="Report title")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mode_to_path = {
        "baseline": args.baseline,
        "early_exit_only": args.early_exit_only,
        "token_budget_only": args.token_budget_only,
        "full_system": args.full_system,
    }

    summary_rows = []
    for mode, path in mode_to_path.items():
        if path:
            rows = load_jsonl(path)
            summary_rows.append(summarize(rows, mode))

    if not summary_rows:
        raise ValueError("No result files were provided.")

    summary_path = out_dir / "summary.tsv"
    report_png = out_dir / "report_one_page.png"
    report_pdf = out_dir / "report_one_page.pdf"

    save_summary_tsv(summary_rows, summary_path)
    make_report(summary_rows, report_png, report_pdf, title=args.title)

    print(f"Saved summary to: {summary_path}")
    print(f"Saved report PNG to: {report_png}")
    print(f"Saved report PDF to: {report_pdf}")


if __name__ == "__main__":
    main()

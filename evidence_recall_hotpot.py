
import argparse
import json
import re
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize(text: str) -> str:
    text = (text or "").lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = " ".join(text.split())
    return text


def contains_norm(context: str, answer: str) -> bool:
    return normalize(answer) in normalize(context)


def get_combined_context(row, include_debug=False):
    context = (
        row.get("used_context")
        or row.get("context")
        or row.get("final_context")
        or ""
    )
    context = row.get("used_context", "") or ""
    if not include_debug:
        return context
    metrics = row.get("metrics", {})
    extra = metrics.get("extra", {}) if isinstance(metrics, dict) else {}
    debug_ctx = extra.get("debug_context", "") if isinstance(extra, dict) else ""
    if debug_ctx:
        return context + "\n" + debug_ctx
    return context


def classify_answer_type(gold: str) -> str:
    gold_n = normalize(gold)
    if gold_n in {"yes", "no"}:
        return "yesno"
    if re.fullmatch(r"[\d,\.\s]+", gold.strip()):
        return "number"
    if len(gold.split()) >= 4:
        return "long_phrase"
    return "entity_or_short_phrase"


def summarize(rows, include_debug=False):
    total = len(rows)
    hit_count = 0
    by_type_total = Counter()
    by_type_hit = Counter()

    for row in rows:
        gold = row.get("gold_answer", "")
        context = get_combined_context(row, include_debug=include_debug)
        ans_type = classify_answer_type(gold)

        by_type_total[ans_type] += 1
        if contains_norm(context, gold):
            hit_count += 1
            by_type_hit[ans_type] += 1

    overall_recall = hit_count / total if total else 0.0

    per_type = {}
    for ans_type, n in by_type_total.items():
        hits = by_type_hit[ans_type]
        per_type[ans_type] = {
            "count": n,
            "hits": hits,
            "recall": hits / n if n else 0.0,
        }

    return {
        "total": total,
        "hits": hit_count,
        "overall_recall": overall_recall,
        "per_type": per_type,
    }


def write_summary_tsv(summary, out_path):
    lines = ["group\tcount\thits\trecall\n"]
    lines.append(
        f"overall\t{summary['total']}\t{summary['hits']}\t{summary['overall_recall']:.4f}\n"
    )
    for group, vals in summary["per_type"].items():
        lines.append(
            f"{group}\t{vals['count']}\t{vals['hits']}\t{vals['recall']:.4f}\n"
        )
    Path(out_path).write_text("".join(lines), encoding="utf-8")


def plot_summary(summary, out_png, title):
    groups = ["overall"] + list(summary["per_type"].keys())
    recalls = [summary["overall_recall"]] + [summary["per_type"][g]["recall"] for g in summary["per_type"]]
    counts = [summary["total"]] + [summary["per_type"][g]["count"] for g in summary["per_type"]]

    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111)
    bars = ax.bar(groups, recalls)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Evidence Recall")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)

    for bar, recall, count in zip(bars, recalls, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{recall:.2f}\n(n={count})",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    fig.savefig(str(Path(out_png).with_suffix(".pdf")), bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Compute evidence recall: whether the gold answer appears in the retrieved context."
    )
    parser.add_argument("--input", required=True, help="Input JSONL result file")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument(
        "--include-debug-context",
        action="store_true",
        help="Also search in metrics.extra.debug_context if available",
    )
    parser.add_argument(
        "--title",
        default="Evidence Recall Report",
        help="Title for the output figure",
    )
    args = parser.parse_args()

    rows = load_jsonl(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = summarize(rows, include_debug=args.include_debug_context)

    summary_json = out_dir / "evidence_recall_summary.json"
    summary_tsv = out_dir / "evidence_recall_summary.tsv"
    report_png = out_dir / "evidence_recall_report.png"

    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_summary_tsv(summary, summary_tsv)
    plot_summary(summary, report_png, args.title)

    print(f"Saved JSON summary: {summary_json}")
    print(f"Saved TSV summary: {summary_tsv}")
    print(f"Saved report PNG: {report_png}")
    print(f"Saved report PDF: {report_png.with_suffix('.pdf')}")
    print(f"Overall evidence recall: {summary['overall_recall']:.4f} ({summary['hits']}/{summary['total']})")


if __name__ == "__main__":
    main()

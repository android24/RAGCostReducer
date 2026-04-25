
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    s = " ".join(s.split())
    return s


def em(pred: str, gold: str) -> int:
    return int(normalize(pred) == normalize(gold))


def f1(pred: str, gold: str) -> float:
    pt = normalize(pred).split()
    gt = normalize(gold).split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    pc = Counter(pt)
    gc = Counter(gt)
    common = sum(min(pc[t], gc[t]) for t in pc)
    if common == 0:
        return 0.0
    p = common / len(pt)
    r = common / len(gt)
    return 2 * p * r / (p + r)


def contains_norm(text: str, target: str) -> bool:
    return normalize(target) in normalize(text)


def is_yesno(ans: str) -> bool:
    return normalize(ans) in {"yes", "no"}


def infer_category(row):
    pred = row.get("prediction", "")
    gold = row.get("gold_answer", "")
    context = row.get("used_context", "")
    metrics = row.get("metrics", {})
    debug_ctx = ""
    if isinstance(metrics, dict):
        extra = metrics.get("extra", {})
        if isinstance(extra, dict):
            debug_ctx = extra.get("debug_context", "")
    combined_context = "\n".join([context or "", debug_ctx or ""])

    score_em = em(pred, gold)
    score_f1 = f1(pred, gold)
    pred_n = normalize(pred)
    gold_n = normalize(gold)

    if score_em == 1:
        return "correct", score_em, score_f1

    if pred_n in {"", "unknown", "unanswerable", "i don t know", "not enough information"}:
        return "unknown_output", score_em, score_f1

    if is_yesno(gold):
        if is_yesno(pred):
            return "yesno_reasoning_error", score_em, score_f1
        return "yesno_type_mismatch", score_em, score_f1

    gold_in_ctx = contains_norm(combined_context, gold)
    pred_in_ctx = contains_norm(combined_context, pred)

    if score_f1 > 0:
        return "partial_answer", score_em, score_f1

    if not gold_in_ctx:
        return "retrieval_failure", score_em, score_f1

    if gold_in_ctx and pred_in_ctx:
        return "ambiguity_or_wrong_entity", score_em, score_f1

    return "reasoning_or_extraction_failure", score_em, score_f1


def write_examples(path, categorized_rows, max_examples=5):
    with open(path, "w", encoding="utf-8") as f:
        for cat, rows in categorized_rows.items():
            f.write(f"## {cat} ({len(rows)})\n\n")
            for row in rows[:max_examples]:
                f.write(f"Q: {row.get('question','')}\n")
                f.write(f"Gold: {row.get('gold_answer','')}\n")
                f.write(f"Pred: {row.get('prediction','')}\n")
                ctx = row.get("used_context", "")[:700].replace("\n", " ")
                f.write(f"Context snippet: {ctx}\n")
                f.write("\n")
            f.write("\n")


def make_plot(out_path, counts, title):
    cats = list(counts.keys())
    vals = [counts[c] for c in cats]

    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle(title, fontsize=16, y=0.97)
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.28)

    ax1 = fig.add_subplot(gs[:, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 1])

    # Horizontal bar chart
    order = sorted(range(len(cats)), key=lambda i: vals[i], reverse=True)
    cats_ord = [cats[i] for i in order]
    vals_ord = [vals[i] for i in order]
    ax1.barh(cats_ord, vals_ord)
    ax1.invert_yaxis()
    ax1.set_title("Error Category Counts")
    ax1.set_xlabel("Count")
    for i, v in enumerate(vals_ord):
        ax1.text(v + 0.1, i, str(v), va="center", fontsize=9)

    # Pie chart for errors only
    error_cats = [c for c in cats if c != "correct"]
    error_vals = [counts[c] for c in error_cats]
    if sum(error_vals) > 0:
        ax2.pie(error_vals, labels=error_cats, autopct="%1.1f%%", startangle=90)
    ax2.set_title("Error Breakdown (excluding correct)")

    # Text summary
    ax3.axis("off")
    total = sum(vals)
    correct = counts.get("correct", 0)
    accuracy = correct / total if total else 0.0
    lines = [
        "Automatic Findings",
        f"• Total examples: {total}",
        f"• Correct: {correct} ({accuracy:.1%})",
    ]
    if error_cats:
        top_err = max(error_cats, key=lambda c: counts[c])
        lines.append(f"• Most common error: {top_err} ({counts[top_err]})")
    for c in cats_ord[:5]:
        if c != "correct":
            lines.append(f"• {c}: {counts[c]}")
    ax3.text(
        0.02, 0.98, "\n".join(lines),
        va="top", ha="left", fontsize=11,
        bbox=dict(boxstyle="round,pad=0.5", alpha=0.12)
    )

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    pdf_path = str(Path(out_path).with_suffix(".pdf"))
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Heuristic error analysis for HotpotQA RAG results.")
    parser.add_argument("--input", required=True, help="Input JSONL result file")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--title", default="HotpotQA Error Analysis", help="Plot title")
    parser.add_argument("--max-examples", type=int, default=5, help="Max examples per category")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(args.input)
    counts = Counter()
    categorized_rows = defaultdict(list)
    summary_lines = ["category\tcount\tfraction\n"]

    for row in rows:
        cat, score_em, score_f1 = infer_category(row)
        row["_em"] = score_em
        row["_f1"] = score_f1
        counts[cat] += 1
        categorized_rows[cat].append(row)

    total = sum(counts.values()) or 1
    for cat, cnt in counts.most_common():
        summary_lines.append(f"{cat}\t{cnt}\t{cnt/total:.4f}\n")

    (out_dir / "error_summary.tsv").write_text("".join(summary_lines), encoding="utf-8")
    write_examples(out_dir / "error_examples.txt", categorized_rows, max_examples=args.max_examples)
    make_plot(out_dir / "error_report.png", counts, args.title)

    print(f"Saved summary: {out_dir / 'error_summary.tsv'}")
    print(f"Saved examples: {out_dir / 'error_examples.txt'}")
    print(f"Saved report: {out_dir / 'error_report.png'}")
    print(f"Saved report PDF: {out_dir / 'error_report.pdf'}")


if __name__ == "__main__":
    main()

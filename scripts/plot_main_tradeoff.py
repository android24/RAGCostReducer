import argparse
import json
import matplotlib.pyplot as plt

def load_one(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--early-exit", required=True)
    parser.add_argument("--token-budget", required=True)
    parser.add_argument("--full-system", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = {
        "baseline": load_one(args.baseline),
        "early_exit": load_one(args.early_exit),
        "token_budget": load_one(args.token_budget),
        "full_system": load_one(args.full_system),
    }

    plt.figure(figsize=(7, 5.5))

    for name, row in rows.items():
        x = row["avg_latency"]
        y = row["em"]
        plt.scatter(x, y, s=100)
        plt.annotate(name, (x, y), xytext=(6, 6), textcoords="offset points", fontsize=9)

    xs = [r["avg_latency"] for r in rows.values()]
    ys = [r["em"] for r in rows.values()]
    plt.xlim(min(xs) - 0.03, max(xs) + 0.03)
    plt.ylim(min(ys) - 0.02, max(ys) + 0.02)

    plt.xlabel("Average Latency (s)")
    plt.ylabel("EM")
    plt.title("Main Tradeoff Across Four Systems")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.out, dpi=220)

if __name__ == "__main__":
    main()
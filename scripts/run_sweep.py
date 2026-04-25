import argparse
import itertools
import json
import os
import subprocess

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-dir", required=True)
    parser.add_argument("--eval", required=True)
    parser.add_argument("--generator", default="hf")
    parser.add_argument("--hf-model", default="google/flan-t5-base")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-examples", type=int, default=100)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 可以扩展这些范围
    max_k_list = [6, 8]
    min_k_list = [3, 4]
    budget_list = [220, 300, 400]
    mode_list = ["baseline", "early_exit_only", "token_budget_only", "full_system"]

    manifest = []

    for mode, max_k, min_k, budget in itertools.product(mode_list, max_k_list, min_k_list, budget_list):
        exp_name = f"{mode}_maxk{max_k}_mink{min_k}_budget{budget}"
        output_path = os.path.join(args.out_dir, f"{exp_name}.jsonl")

        cmd = [
            "python", "-m", "scripts.run_eval",
            "--index-dir", args.index_dir,
            "--eval", args.eval,
            "--generator", args.generator,
            "--hf-model", args.hf_model,
            "--device", args.device,
            "--mode", mode,
            "--output", output_path,
            "--max-examples", str(args.max_examples),
            "--override-max-k", str(max_k),
            "--override-min-k", str(min_k),
            "--override-budget", str(budget),
        ]

        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)

        manifest.append({
            "name": exp_name,
            "mode": mode,
            "max_k": max_k,
            "min_k": min_k,
            "budget": budget,
            "output": output_path,
        })

    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

if __name__ == "__main__":
    main()
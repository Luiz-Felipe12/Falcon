"""Mede uma execução de 500 iterações e projeta o custo da primeira rodada."""

import argparse
import json
import os
import time

from run_ablation import run_variant, split_for_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="income")
    parser.add_argument("--model", default="lr")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--n-iters", type=int, default=500)
    parser.add_argument("--out", default="reward_ablation/runtime_estimate.json")
    args = parser.parse_args()

    started = time.perf_counter()
    split = split_for_seed(args.seed, args.dataset, args.num_samples)
    run_variant(args.seed, split, args.model, "V0", args.n_iters)
    elapsed = time.perf_counter() - started
    total = elapsed * 2 * 1 * 8 * 10
    result = {
        "measured_seconds_one_execution": elapsed,
        "projected_seconds_round1": total,
        "projected_hours_round1": total / 3600.0,
        "executions_round1": 160,
        "exceeds_four_hours": total > 4 * 3600,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))
    if result["exceeds_four_hours"]:
        print("AVISO: a projeção excede quatro horas; não iniciar a rodada integral.")


if __name__ == "__main__":
    main()

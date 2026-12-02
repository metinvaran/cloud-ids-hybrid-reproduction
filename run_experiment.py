from __future__ import annotations

import argparse
from pathlib import Path

from cloudids.demo import create_demo_csv
from cloudids.experiment import run_experiment


def main():
    parser = argparse.ArgumentParser(description="Reproduction-style hybrid cloud IDS experiment")
    parser.add_argument("--csv", help="Path to a CSV dataset. Use --demo for a small synthetic pipeline check.")
    parser.add_argument("--test-csv", help="Optional separate labeled test CSV. If omitted, a stratified hold-out split is made.")
    parser.add_argument("--target", default="label", help="Target/label column (default: label)")
    parser.add_argument("--output", default="outputs", help="Output folder (default: outputs)")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row cap for quick runs")
    parser.add_argument("--candidate-count", type=int, default=30)
    parser.add_argument("--particles", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--demo", action="store_true", help="Run a deterministic synthetic demo, not a paper benchmark")
    args = parser.parse_args()
    csv_path = args.csv
    if args.demo:
        demo_path = Path(args.output) / "synthetic_demo.csv"
        demo_path.parent.mkdir(parents=True, exist_ok=True)
        create_demo_csv(str(demo_path), seed=args.seed)
        csv_path = str(demo_path)
    if not csv_path:
        parser.error("Provide --csv PATH or use --demo")
    result = run_experiment(csv_path, args.target, args.output, max_rows=args.max_rows,
                            seed=args.seed, candidate_count=args.candidate_count,
                            particles=args.particles, iterations=args.iterations, test_csv=args.test_csv)
    print(f"Saved experiment outputs to: {Path(args.output).resolve()}")
    print(f"Rows: {result['rows_used']}; features selected: {result['selected_features']}")
    print(f"Hybrid macro-F1: {result['hybrid_ig_chi2_pso_smote_rf']['f1_macro']:.4f}")


if __name__ == "__main__":
    main()

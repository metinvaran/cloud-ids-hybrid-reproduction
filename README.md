# Hybrid Cloud IDS Reproduction

## GitHub Codespaces: one-file workflow

Open this repository in GitHub Codespaces and open `main.py`. The dev container installs the Python dependencies when it is created. Run `main.py` with **Run Python File** (or press F5 and choose “Cloud IDS demo”) to generate the synthetic demo figures. The full experiment entry point, plots, PSO loop and CSV handling are together in this one file for iterative editing.

The default run uses generated synthetic data so it can run before benchmark files are added. These figures are a pipeline demonstration, not results from the paper. After downloading UNSW-NB15, run the real benchmark from the Codespaces terminal:

```bash
python main.py --csv data/UNSW_NB15_training-set.csv --test-csv data/UNSW_NB15_testing-set.csv --target attack_cat --output outputs/unsw
```

For binary classification, use `--target label`. Kyoto or another CSV can be passed the same way with its own label-column name. Benchmark files remain local to the Codespace and are not committed to the public repository.

Python implementation of the core workflow reported by Bakro et al. (2023): hybrid feature selection using Information Gain, Chi-square and Particle Swarm Optimization (PSO), SMOTE for training-set imbalance, and a Random Forest intrusion classifier.

> **Reproduction note:** The article reports experiments on UNSW-NB15 and Kyoto 2006+, but does not provide an official executable artifact in the article record. This repository implements the stated method as a transparent, reproducible reference. It does not claim exact reproduction of the paper's reported scores; data preparation, split, seeds and hyperparameters affect results. The quick demo uses synthetic data and is only a pipeline check.

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Quick pipeline check (writes plots and a model under `outputs/`):

```bash
python run_experiment.py --demo
```

Run on a benchmark CSV after downloading it from its original source. To use the official UNSW-NB15 train/test files separately:

```bash
python run_experiment.py --csv data/UNSW_NB15_training-set.csv --test-csv data/UNSW_NB15_testing-set.csv --target label --output outputs/unsw
```

For a multiclass run with attack names, use the attack-category field instead, if present:

```bash
python run_experiment.py --csv data/UNSW_NB15_training-set.csv --test-csv data/UNSW_NB15_testing-set.csv --target attack_cat --output outputs/unsw-multiclass
```

For a fast development run, add `--max-rows 12000`. For a more extensive PSO search, increase `--particles` and `--iterations`. The PSO wrapper is intentionally kept configurable because runtime grows with both settings and dataset size.

## Outputs

- `metrics_comparison.png` — baseline RF vs. the hybrid workflow on the held-out partition.
- `confusion_matrix.png` — row-normalized test confusion matrix.
- `feature_importance.png` — RF importances for the selected features.
- `pso_fitness.png` — best validation fitness across PSO iterations.
- `metrics.json`, `feature_ranking.csv`, `selected_features.csv` — machine-readable results.
- `hybrid_cloud_ids.joblib` — fitted preprocessing and final estimator.

Resampling and feature selection happen using training data only. A separate stratified hold-out set is used for the final figures. `--max-rows` is a convenience for development; use the full dataset for a benchmark run.

## Method

1. Split rows into stratified training and test partitions.
2. Impute missing values and encode categorical columns; fit preprocessing on the training partition only.
3. Rank features by the mean rank from mutual information (Information Gain proxy) and non-negative Chi-square scores.
4. Run binary PSO over the top-ranked candidate pool. Fitness is validation balanced accuracy with a small subset-size penalty.
5. Apply SMOTE only to the selected training features, then fit Random Forest.
6. Compare against an all-feature Random Forest baseline and export plots, scores and the fitted pipeline.

This is an explicit implementation choice where the paper abstract does not fully determine every software detail. The method label “Information Gain proxy” avoids claiming that mutual information is bit-for-bit identical to any specific IG estimator used by the authors.

## Datasets and related open-source projects

- [UNSW-NB15 official dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset)
- [Kyoto 2006+ official dataset page](https://www.takakura.com/Kyoto_data/)
- [scikit-learn](https://github.com/scikit-learn/scikit-learn) — preprocessing, Random Forest and metrics.
- [imbalanced-learn](https://github.com/scikit-learn-contrib/imbalanced-learn) — SMOTE and leakage-safe resampling pipeline.
- [PySwarms](https://github.com/ljvmiranda921/pyswarms) — optional general-purpose PSO library; this project includes a small auditable binary PSO routine instead.
- [CICFlowMeter](https://github.com/ahlashkari/CICFlowMeter) — network-flow feature extraction reference for a future PCAP-to-IDS extension. It is not required by this tabular CSV experiment.

## Citation

M. Bakro, R. R. Kumar, A. A. Alabrah, Z. Ashraf, M. N. Ahmed, M. Shameem, and A. Abdelsalam, “An Improved Design for a Cloud Intrusion Detection System Using Hybrid Features Selection Approach With ML Classifier,” *IEEE Access*, vol. 11, pp. 64228–64247, 2023. DOI: [10.1109/ACCESS.2023.3289405](https://doi.org/10.1109/ACCESS.2023.3289405).

The article is the source for the overall IG + Chi-square + PSO + SMOTE + Random Forest design and its UNSW-NB15/Kyoto evaluation. This repository is an independent educational implementation; it is not affiliated with the authors or IEEE.

## License

MIT. Benchmark datasets retain their original licenses and terms; download them from the source publishers.

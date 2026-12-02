# Data

Dataset files are intentionally not committed. Download UNSW-NB15 or Kyoto 2006+ from the original dataset source and keep the CSV files here, or pass another CSV path to the CLI.

- UNSW-NB15: https://research.unsw.edu.au/projects/unsw-nb15-dataset
- Kyoto 2006+: https://www.takakura.com/Kyoto_data/

For a local CSV, pass `--target` with its class-label column. The loader handles numeric and categorical columns and drops common identifier/row-index fields only when explicitly configured.

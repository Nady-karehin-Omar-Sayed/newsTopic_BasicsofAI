# Shared AG News data

Run `notebooks/00_data_exploration_baseline.ipynb` to download AG News and create:

- `data/processed/train.csv` — 108,000 examples
- `data/processed/validation.csv` — 12,000 examples
- `data/processed/test.csv` — 7,600 official test examples
- `data/processed/metadata.json` — seed, label map, split details

The official test set must only be used for final evaluation. All model owners must use these exact shared split files.
Dataset: https://huggingface.co/datasets/fancyzhx/ag_news

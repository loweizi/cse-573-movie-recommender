## macOS / Linux — one command

```bash
bash scripts/setup_models.sh
```

The script creates `backend/.venv` if missing, installs `backend/requirements.txt`, downloads the official MovieLens 20M dataset if necessary, runs the **existing** `backend/prepare_movielens20m.py` with 5,000 users, 5,000 movies and seed 42, and checks that the resulting artifacts exist and contain expected data. Download is roughly 190 MB compressed; training can take several minutes and needs free disk space and memory. This step does **not** configure PostgreSQL, TMDb credentials, or the React frontend; see `SETUP.md` for those.

## Windows PowerShell

```powershell
py -m venv backend/.venv
backend/.venv/Scripts/python.exe -m pip install -r backend/requirements.txt
backend/.venv/Scripts/python.exe scripts/setup_models.py
```

## Reuse already-downloaded raw data

Put `ratings.csv`, `movies.csv`, and `tags.csv` into `data/raw/ml-20m/`, then:

```bash
bash scripts/setup_models.sh --skip-download
```

## Check an existing setup without retraining

```bash
backend/.venv/bin/python scripts/setup_models.py --check-only
```

## Customize dataset sampling

```bash
bash scripts/setup_models.sh --users 5000 --movies 5000 --seed 42
```

**Important:** This retrains the model, so it may overwrite existing local `.pkl` and processed CSV artifacts. Back up any existing model outputs if you need to preserve them. Do not commit the large `.pkl`/`.gpickle` artifacts. The dataset is downloaded from GroupLens; consult its license and usage terms. Use a Python version compatible with the pinned dependencies in `backend/requirements.txt` (Python 3.9–3.11 is a safer choice for this repository).

Generated files:
- `backend/ml_models/models/itemknn.pkl`
- `backend/ml_models/data/processed/user_history.pkl`
- `backend/ml_models/data/knowledge_graph/movie_kg.gpickle`
- `backend/ml_models/data/processed/movies.csv`, `train.csv`, `test.csv`

The repository already includes `links.csv`. The model setup does not generate it.

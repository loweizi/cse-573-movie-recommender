# Local setup — CSE 573 Movie Recommendation System

Commands assume you start at the **repository root**, with `backend/` and `frontend/` directly under it (no `App/` prefix).

The project includes a Flask/React recommendation demo and a separate research evaluation pipeline comparing **ItemKNN**, **SASRec**, **GraphRAG**, **ItemKNN + GraphRAG**, and **SASRec + GraphRAG**. The demo and temporal evaluation use **different generated artifacts**; completing one setup does not automatically prepare the other.

## 1. Prerequisites

- Python with `venv` and `pip` (Python **3.9** was used in the known working environment)
- Node.js and npm
- PostgreSQL (Postgres.app, Homebrew, or platform installer)
- A **TMDb v3 API key**, not the API Read Access Token
- MovieLens 20M dataset for rebuilding the recommendation and evaluation artifacts

## 2. PostgreSQL

Start PostgreSQL using your installed distribution. For macOS Postgres.app, open Postgres.app and start the server; for Homebrew, use the service corresponding to your installed version.

```bash
pg_isready
createdb movie_recommendation
```

If the database already exists, continue. If there is a connection or permission error, fix the local PostgreSQL configuration. The database name must match `DATABASE_URL`.

## 3. Backend environment

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.

Create `backend/.env` (**never commit it**):

```dotenv
DATABASE_URL=postgresql://localhost/movie_recommendation
TMDB_API_KEY=replace_with_your_tmdb_v3_api_key
SECRET_KEY=replace_with_a_random_secret
JWT_SECRET_KEY=replace_with_a_different_random_secret
```

Adjust `DATABASE_URL` if your PostgreSQL instance needs credentials or a nondefault port. Generate separate secrets using:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

If `backend/.env.example` exists, use its current variable names and defaults in preference to this illustrative template.

Initialize the database if needed:

```bash
python init_db.py
```

All subsequent backend commands assume you are in `backend/` with the virtual environment active.

## 4. Download MovieLens 20M

Download **MovieLens 20M** from [GroupLens](https://grouplens.org/datasets/movielens/20m/) and extract it to the raw data location expected by the preprocessing scripts. The previously used layout was:

```text
data/
└── raw/
    └── ml-20m/
        ├── ratings.csv
        ├── movies.csv
        ├── tags.csv
        └── links.csv
```

This `data/` directory is relative to the **repository root**, not `backend/`. Before running a preprocessing script, inspect its configured input path and command-line options; do not assume every script uses the same path.

Do not commit the downloaded dataset to Git.

## 5. Application model/data artifacts

A fresh clone may not include these generated files used by the personalized recommendation demo:

```text
backend/ml_models/models/itemknn.pkl
backend/ml_models/data/processed/user_history.pkl
backend/ml_models/data/processed/movies.csv
backend/ml_models/data/processed/train.csv
backend/ml_models/data/processed/test.csv
backend/ml_models/data/processed/links.csv
backend/ml_models/data/knowledge_graph/movie_kg.gpickle
```

The application preprocessing script is `backend/prepare_movielens20m.py`. Check the script for its exact inputs, outputs, and available options before running it. The team can either share compatible generated artifacts separately or rebuild them using a documented, verified workflow.

From `backend/`, check whether the required artifacts exist:

```bash
ls -lh ml_models/models/itemknn.pkl
ls -lh ml_models/data/processed/user_history.pkl
ls -lh ml_models/data/processed/links.csv
ls -lh ml_models/data/knowledge_graph/movie_kg.gpickle
```

**Important:** The temporal evaluation checkpoint at `ml_models/models/temporal_evaluation/itemknn.pkl` is **not** the same file as the application checkpoint at `ml_models/models/itemknn.pkl`. Do not overwrite one with the other without checking the application's loading configuration.

## 6. Run backend

From `backend/` with `.venv` active:

```bash
python app.py
```

The previously tested development server used <http://127.0.0.1:8000>. If your server uses another port, check `app.py` and update the frontend API settings accordingly.

## 7. Frontend

In a second terminal, starting from the repository root:

```bash
cd frontend
npm install
npm start
```

Open <http://localhost:3000/demo>.

`frontend/src/api.js` defaults to `http://127.0.0.1:8000/api` and supports `REACT_APP_API_BASE_URL`. The demo also uses `REACT_APP_API_URL` for the Flask origin. If you change ports, keep both consistent, for example:

```dotenv
REACT_APP_API_BASE_URL=http://127.0.0.1:8000/api
REACT_APP_API_URL=http://127.0.0.1:8000
```

Do **not** re-add the previously problematic `proxy` entry to `frontend/package.json`.

## 8. Application smoke tests

With the backend running:

```bash
curl -s 'http://127.0.0.1:8000/api/movielens/users' | python3 -m json.tool | head -35
curl -s 'http://127.0.0.1:8000/api/movielens/users/71' | python3 -m json.tool | head -45
curl -s 'http://127.0.0.1:8000/api/recommendations?demo_user_id=71&mode=hybrid&limit=5' | python3 -m json.tool
```

Verify that the recommendation response reports `fallback: false`, `history_source: "movielens"`, and nonempty recommendations with scores and movie metadata. Try switching users on the React `/demo` page. User `100` was absent from the previous 5,000-user training subset and may trigger fallback.

## 9. Temporal research evaluation: prepare the data

The research pipeline uses a **global temporal split**, not the older per-user chronological split. The preparation script is:

```text
backend/prepare_temporal_evaluation.py
```

It creates a separate evaluation dataset and a time-filtered knowledge graph. In the previously tested configuration, the two global cutoffs were:

- Training cutoff: **2009-10-20 07:33:41 UTC**
- Validation cutoff: **2012-03-31 00:49:08 UTC**

The previously prepared dataset had **1,408,084 training interactions**, **166,910 validation interactions**, **2,912 test users**, and a **5,000-movie training catalog**. These figures are a reference for the tested configuration, not a guarantee for changed preprocessing settings.

From `backend/`, first inspect the preparation script's CLI and input path:

```bash
python prepare_temporal_evaluation.py --help
```

If the script does not implement `--help`, open it and check the `__main__` block before running. With the expected raw data in place and paths verified, run:

```bash
python prepare_temporal_evaluation.py
```

Expected evaluation outputs include:

```text
backend/ml_models/data/temporal_evaluation/
    train.csv
    validation.csv
    test.csv
    movies.csv
    split_metadata.json

backend/ml_models/data/knowledge_graph/temporal_evaluation/
    movie_kg.gpickle
```

The knowledge graph must be constructed from training-period information where timestamps are available. Verify the preprocessing and graph provenance when changing the pipeline; merely loading a graph does not establish that it is leakage-free.

## 10. Train the temporal evaluation models

Train these models **after** preparing the temporal dataset. The resulting checkpoints are separate from the application/demo model files.

### ItemKNN

From `backend/`:

```bash
python -c "import pandas as pd; from ml_models.itemknn import ItemKNN; from pathlib import Path; train=pd.read_csv('ml_models/data/temporal_evaluation/train.csv'); model=ItemKNN(k=20); model.fit(train); out=Path('ml_models/models/temporal_evaluation/itemknn.pkl'); out.parent.mkdir(parents=True,exist_ok=True); model.save(out); print('Saved:',out)"
```

### SASRec

```bash
python sasrec_train_temporal.py \
  --ratings ml_models/data/temporal_evaluation/train.csv \
  --movies ml_models/data/temporal_evaluation/movies.csv \
  --output ml_models/models/temporal_evaluation/sasrec.pt \
  --epochs 10
```

The tested run trained SASRec for 10 epochs on Apple Silicon using MPS. CPU training may be slower; GPU availability and supported devices depend on the local PyTorch installation. Ten epochs is the **tested baseline setting**, not a validation-selected optimum.

Confirm both checkpoints exist:

```bash
ls -lh ml_models/models/temporal_evaluation/itemknn.pkl
ls -lh ml_models/models/temporal_evaluation/sasrec.pt
```

## 11. Evaluate the five recommenders

The active evaluator is:

```text
backend/evaluate_recommenders_temporal.py
```

It compares:

1. ItemKNN
2. SASRec
3. GraphRAG
4. ItemKNN + GraphRAG
5. SASRec + GraphRAG

Start with a quick smoke test:

```bash
python evaluate_recommenders_temporal.py --temporal --users 10
```

Then run a larger sample:

```bash
python evaluate_recommenders_temporal.py --temporal --users 500
```

For the full previously prepared test cohort:

```bash
python evaluate_recommenders_temporal.py --temporal --users 2912
```

The full run can take tens of minutes, depending on hardware and model settings.

The evaluator reports **Precision@10, Recall@10, NDCG@10, ILD@10**, and per-model runtime. Results are written to:

```text
backend/ml_models/evaluation/temporal_results/
    summary.csv
    details.csv
```

**Warning:** The evaluator may overwrite `summary.csv` and `details.csv` on each run. Preserve results before starting another evaluation:

```bash
mkdir -p ml_models/evaluation/temporal_results/archive
cp ml_models/evaluation/temporal_results/summary.csv ml_models/evaluation/temporal_results/archive/summary_2912_users.csv
cp ml_models/evaluation/temporal_results/details.csv ml_models/evaluation/temporal_results/archive/details_2912_users.csv
```

Use the `2912_users` suffix **only after actually running the 2,912-user evaluation**; otherwise label the files with the correct cohort size.

### Interpreting results

A 10-user smoke test may produce zero hits for every model; it primarily checks that the pipeline executes. Use the larger cohort for meaningful comparisons. A graph-based reranker does **not** automatically improve ranking accuracy. Tune model hyperparameters and GraphRAG blending weights on the **validation split**, not the held-out test set, before reporting optimized final results.

The older per-user split and evaluation scripts have been retained under `backend/experiments/legacy/` for reference. Do not compare their metrics directly with the global-temporal evaluation without clearly explaining the protocol differences.

## 12. Model checkpoints: train locally by default (optional pretrained handoff)

**Default workflow: model checkpoints are generated locally by running the training/preparation scripts; they are intentionally not committed to Git.** A fresh clone is expected to contain the source code and instructions, **not** pretrained model files. You do **not** need to obtain someone else's weights to run the project if you follow Sections 4, 9, and 10.

From a fresh clone, use this order:

1. Install dependencies and obtain the MovieLens 20M dataset (Sections 3–4).
2. Run `python prepare_movielens20m.py` for the **application/demo** artifacts (Section 5), if you want to run the demo.
3. Run `python prepare_temporal_evaluation.py` to generate the **research** train/validation/test files, split metadata, and time-filtered knowledge graph (Section 9).
4. Train ItemKNN and SASRec using the commands in Section 10. GraphRAG reads the generated knowledge graph; the hybrid models combine existing models and do not have independent neural checkpoints.
5. Run the temporal evaluation and preference ablation commands in Sections 11 and 14.

The scripts create the following **local** artifacts (paths relative to `backend/`):

| Local artifact | Purpose | Generated by |
| --- | --- | --- |
| `ml_models/models/temporal_evaluation/itemknn.pkl` | Fitted ItemKNN model (not neural weights) | Section 10 ItemKNN training |
| `ml_models/models/temporal_evaluation/sasrec.pt` | SASRec neural weights and supporting checkpoint metadata | Section 10 SASRec training |
| `KG_DIR/temporal_evaluation/movie_kg.gpickle` | Time-filtered graph for GraphRAG (not neural weights) | Section 9 preprocessing |
| `ml_models/data/temporal_evaluation/{train,validation,test,movies}.csv` | Temporal research data | Section 9 preprocessing |
| `ml_models/data/temporal_evaluation/split_metadata.json` | Split timestamps, seed, counts, and graph metadata | Section 9 preprocessing |
| `ml_models/evaluation/temporal_results/best_alpha.json` | Optional validation-tuned hybrid blend setting, if generated | `tune_graphrag_temporal.py` |

To check whether the two trained research checkpoints have been generated on your machine:

```bash
ls -lh ml_models/models/temporal_evaluation/itemknn.pkl \
       ml_models/models/temporal_evaluation/sasrec.pt
python -c "from ml_models.config import KG_DIR; print('Temporal KG:', KG_DIR / 'temporal_evaluation/movie_kg.gpickle')"
```

**Optional: use the original pretrained checkpoints instead of retraining.** If a teammate needs to reproduce the *exact* reported run without retraining, the person who ran that experiment can share the matching `itemknn.pkl`, `sasrec.pt`, temporal KG, `split_metadata.json`, and relevant evaluation CSVs through a team-controlled shared folder. Place them at the same relative paths under `backend/`. This is an **optional convenience**, not a setup requirement. No pretrained download link is currently provided in this document.

Retraining with the same data and settings should reproduce the methodology, but **may not produce bit-for-bit identical checkpoints or metrics**, particularly for SASRec due to randomness and hardware-dependent behavior. Use the saved split metadata and documented seeds/settings in Section 13 when comparing runs. Do not mix application/demo checkpoints with research checkpoints: they were prepared using different splits.

**Application/demo artifacts are separate:** `ml_models/models/itemknn.pkl`, `ml_models/data/processed/user_history.pkl`, and the application knowledge graph are created by the application preprocessing workflow in Section 5; they are not interchangeable with the temporal research artifacts.

## 13. Exact train/validation/test methodology

The **reported research benchmark** uses MovieLens 20M with a **global timestamp-based 80%/10%/10% temporal partition**, rather than a random interaction split or the older per-user 80/20 demo split. The preprocessing script computes timestamp quantiles from the full ratings dataset, then uses these boundaries:

| Partition | Timestamp condition | Use |
| --- | --- | --- |
| Training | `timestamp <= train_cutoff_unix` | Train ItemKNN and SASRec; build training-period KG; learn user histories/preferences |
| Validation | `train_cutoff_unix < timestamp <= validation_cutoff_unix` | Model selection / hyperparameter tuning; do not use for final reported test metrics |
| Test | `timestamp > validation_cutoff_unix` | Final held-out ranking evaluation |

For the previously tested cohort, the UTC cutoffs were **2009-10-20 07:33:41** and **2012-03-31 00:49:08**. The prepared dataset had **1,408,084 training interactions**, **166,910 validation interactions**, **2,912 evaluated users**, and **5,000 training-catalog movies**. The **actual run's** authoritative values are in `ml_models/data/temporal_evaluation/split_metadata.json`; confirm them instead of assuming all regenerations are identical.

The preparation script defaults to `--users 5000 --movies 5000 --seed 42 --min-train 4`. It samples eligible users, chooses popular catalog movies using **training-period interactions only**, deduplicates user/movie ratings **within each period** (keeping the latest), and removes already-seen items from subsequent periods. It selects **one chronological unseen warm-start test movie per eligible user**. This means Recall@K is a one-target hit indicator and Precision@K is that indicator divided by K; do not describe it as evaluating every future movie for each user.

Graph tags are restricted to timestamps at or before the training cutoff, where timestamps exist. The temporal evaluator checks cutoff validity and that the loaded model checkpoints and KG match the expected cohort/catalog. The exact split is reproducible only with the same raw MovieLens data, preprocessing code, parameters, and dependency behavior.

**Training and model scoring:**

- **ItemKNN:** `ItemKNN(k=20)` fitted on `temporal_evaluation/train.csv`, serialized as `itemknn.pkl`.
- **SASRec:** 10 training epochs in the documented run; training-script defaults include `batch-size=128`, `max-len=50`, `hidden-dim=64`, `heads=2`, `layers=2`, `lr=0.001`, and random seed 42. The `.pt` checkpoint contains both weights and the item-ID mappings needed for inference.
- **GraphRAG:** Uses the time-filtered movie KG to rerank candidates; the graph itself is a data artifact, not an independently trained neural checkpoint.
- **Hybrids:** `ItemKNN + GraphRAG` and `SASRec + GraphRAG` blend normalized scores. The temporal evaluation default is `--alpha 0.7`; validation tuning can produce `best_alpha.json`. Do **not** claim that the tested alpha was validation-optimal without checking the saved tuning results and actual evaluation command.

To inspect the recorded split:

```bash
python -m json.tool ml_models/data/temporal_evaluation/split_metadata.json
```

## 14. Four-mode personalized reranking, multi-K evaluation, and significance

This is **separate from** `evaluate_recommenders_temporal.py` in Section 11. The preference ablation compares **baseline** (no preference reranking), **diversity** (genre/tag/decade reranking), **runtime** (movie-length preference reranking), and **both**. Director/actor diversity is **not part of the verified results** and should not be described as implemented unless its metadata integration and evaluation have actually been completed.

From `backend/`, run a small smoke test:

```bash
python experiments/evaluate_preference_ablation.py \
  --users 20 \
  --models "ItemKNN + GraphRAG" \
  --ks 5 10 20 \
  --runtimes ml_models/data/processed/movie_runtimes.csv
```

Reproduce the **reported 2,912-user multi-K primary-hybrid ablation**:

```bash
python experiments/evaluate_preference_ablation.py \
  --users 2912 \
  --models "ItemKNN + GraphRAG" \
  --ks 5 10 20 \
  --runtimes ml_models/data/processed/movie_runtimes.csv
```

To evaluate all five models at all three cutoffs, omit `--models`; this is a **different, larger run** and is not the same as the completed multi-K primary-hybrid run. The previously completed K=10 evaluation covered all five models.

Multi-K outputs (the next run overwrites them):

```text
ml_models/evaluation/temporal_results/preference_ablation_summary_multi_k.csv
ml_models/evaluation/temporal_results/preference_ablation_details_multi_k.csv
```

The evaluator uses the **same held-out users and candidate pool** across four effects, reranks once up to max K, and evaluates its prefixes at K=5, 10, and 20. Metrics include Precision@K, Recall@K, NDCG@K, genre/tag/decade ILD, runtime compatibility/coverage, and offline latency. These results are **offline**, not user-study results.

Run paired statistical significance tests **after** the full per-user multi-K details exist:

```bash
python experiments/test_preference_significance.py \
  --resamples 10000 \
  --seed 573
```

Expected output:

```text
ml_models/evaluation/temporal_results/preference_ablation_significance_multi_k.csv
```

The completed primary-hybrid run tested **2,912 paired users** at each cutoff with **10,000 paired bootstrap resamples** for unadjusted percentile 95% CIs, two-sided paired sign-flip permutation p-values, and Holm-adjusted p-values **within each model and K** (21 metric/effect comparisons per cutoff; 63 total for the one model). For the combined reranker, genre/tag/decade ILD and runtime compatibility improved significantly at all three K values after correction; Precision, Recall, and NDCG did **not** show significant changes. Non-significant accuracy changes do **not** establish equivalence.

The React evaluation dashboard reads the aggregate and significance CSVs through Flask endpoints. Make sure those CSVs are present on a teammate's machine; otherwise the dashboard cannot show your recorded results. **Model weights, per-user evaluation details, and summary/significance CSVs are different files** and serve different purposes.

## 15. What belongs in Git

**Commit:** application and evaluation source code, dependency manifests, documentation, and small reviewed configuration files.

**Usually exclude:** virtual environments, `.env` secrets, downloaded MovieLens files, generated CSV datasets, knowledge-graph binaries, trained `.pkl`/`.pt` checkpoints, and large per-user evaluation outputs. These are generated locally by default. Sharing pretrained artifacts outside Git is optional for teammates who want to reproduce an existing run without retraining.

Ignoring a file in Git does not delete the local copy. For a fresh clone, the expected workflow is to download the raw dataset, regenerate the temporal data/graph, and train the models. Obtaining compatible pretrained artifacts separately is an optional shortcut.

## 16. Windows/Linux notes and troubleshooting

Use your platform's PostgreSQL installer/service and virtual environment activation commands. If dependencies fail on your Python version, report the version and error to the team rather than silently upgrading model libraries: serialized models can be version-sensitive.

See [DEMO_TROUBLESHOOTING.md](DEMO_TROUBLESHOOTING.md) for additional diagnostics.

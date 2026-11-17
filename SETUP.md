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

## 12. Personalized Preference Profiles and ablation dashboard

The demo now supports **automatically learned preferences** from positive MovieLens ratings: attribute-specific diversity (genre, tag, decade) and preferred movie runtime (rating-weighted mean and standard deviation). The user does **not** manually set preference weights. The demo exposes four comparison settings: **Baseline**, **Diversity**, **Runtime**, and **Both**, independently of the underlying recommender model.

### Check the personalization API

With Flask running, from `backend/`:

```bash
curl -s 'http://127.0.0.1:8000/api/recommendations?mode=hybrid&limit=10&demo_user_id=227&personalized=true&preference_effect=both' | python -m json.tool
```

A working personalized response should contain `fallback: false`, `history_source: "movielens"`, `learned_preferences`, and recommendations. The learned profile is under **`learned_preferences`** (not `preference_profile`). The profile may include `feedback_source`, `positive_movie_count`, `diversity`, `runtime_mean`, `runtime_sigma`, and `runtime_sample_size`. Test all four values of `preference_effect`: `baseline`, `diversity`, `runtime`, `both`. Different rankings are expected for at least some users, but identical recommendations for a particular user are not automatically an error.

Run the personalization unit tests:

```bash
python -m unittest discover -s experiments -p test_preference_ablation.py -v
```

### Offline runtime metadata

The ablation evaluator requires a local CSV for movie-runtime compatibility:

```text
backend/ml_models/data/processed/movie_runtimes.csv
```

Its required columns are **`movieId,runtime`**, where `movieId` is the MovieLens ID and `runtime` is the movie duration in minutes. This file is **not** the MovieLens `links.csv` mapping and is not automatically produced by the original temporal evaluation. Obtain a compatible CSV from the team, or build it from `links.csv` and TMDB movie details. If the team has added `backend/experiments/build_movie_runtimes.py`, run it with the backend `.env` configured:

```bash
python experiments/build_movie_runtimes.py
```

Check that the file was created before evaluating:

```bash
ls -lh ml_models/data/processed/movie_runtimes.csv
```

TMDB requests may be rate-limited. Do not commit API keys; if runtime metadata is missing, the evaluator can still check relevance/diversity, but **Runtime Only and Both cannot be meaningfully evaluated for runtime compatibility**.

### Run the four-mode temporal ablation

This evaluation is **separate** from `evaluate_recommenders_temporal.py` in Section 11.

The evaluator compares four preference reranking configurations:

- **Baseline:** No preference reranking
- **Diversity:** Personalized attribute-specific diversity reranking
- **Runtime:** Personalized movie-runtime reranking
- **Both:** Combined diversity and runtime reranking

The evaluation supports **K = 5, 10, and 20**, measuring Precision@K, Recall@K, NDCG@K, genre/tag/decade diversity (ILD), runtime compatibility, and recommendation latency.

From `backend/`:

```bash
# Quick smoke test (one model, 20 users)
python experiments/evaluate_preference_ablation.py \
  --users 20 \
  --models "ItemKNN + GraphRAG" \
  --ks 5 10 20 \
  --runtimes ml_models/data/processed/movie_runtimes.csv

# Full evaluation (all five models, 2,912 users)
python experiments/evaluate_preference_ablation.py \
  --users 2912 \
  --ks 5 10 20 \
  --runtimes ml_models/data/processed/movie_runtimes.csv
```

**Alternative: Evaluate only ItemKNN + GraphRAG**

To reproduce the full multi-K evaluation used for the primary hybrid model:

```bash
python experiments/evaluate_preference_ablation.py \
  --users 2912 \
  --models "ItemKNN + GraphRAG" \
  --ks 5 10 20 \
  --runtimes ml_models/data/processed/movie_runtimes.csv
```

**Output files**

Results are saved to:

```text
backend/ml_models/evaluation/temporal_results/
├── preference_ablation_summary_multi_k.csv
└── preference_ablation_details_multi_k.csv
```

- `preference_ablation_summary_multi_k.csv`: Aggregated evaluation metrics grouped by recommendation model, reranking effect, and K.
- `preference_ablation_details_multi_k.csv`: Per-user evaluation metrics for each model, reranking effect, and K.

The multi-K summary file is also used by the evaluation dashboard to display results for different recommendation cutoffs.

**Note:** The previously generated K=10 results cover all five models. The completed full multi-K evaluation currently covers ItemKNN + GraphRAG only. To generate K=5, 10, and 20 results for all five models, run the full evaluation command above without `--models`.

For the original K=10-only evaluation, use `--k 10` instead of `--ks 5 10 20`. This preserves the original output format and filenames.

The summary includes the model, preference effect, Precision@10, Recall@10, NDCG@10, genre/tag/decade intra-list diversity, runtime compatibility, runtime metadata coverage, retrieval/reranking/total latency, and evaluated user count. **Evaluation output may be overwritten by subsequent runs.** Share or archive the completed 2,912-user summary if teammates need to show the same results without rerunning the experiment.

The full evaluation previously completed with **2,912 users and all five models**. Runtime coverage was approximately 99%, varying by model and mode. Diversity and runtime compatibility generally improved, but relevance changes were mixed. These are **offline observations**, not evidence of statistical significance or user satisfaction. Do not describe the small NDCG differences as proven improvements.

### Display results in React

Run Flask (`python app.py`) and React (`npm start`), then open `http://localhost:3000/demo`. The Demo page should retain its MovieLens user selection, learned profile, and live recommendations and include an **Offline Ablation Evaluation** dashboard with graphs and explanations. The dashboard reads saved evaluation results through the backend; it does **not** rerun the evaluator when the page loads. If results are missing, first confirm the summary CSV exists, restart Flask after any route changes, and inspect the browser Network tab for the evaluation endpoint response. If the frontend dashboard component is not present in a fresh clone, ensure the updated `Demo.js` and `EvaluationDashboard.js` were committed and imported correctly.

### What teammates need in a fresh clone

In addition to the application artifacts in Section 5 and temporal artifacts in Sections 9–10, the personalized demo/evaluation needs the personalization source code, the evaluation script and tests, and either a shared runtime CSV or a way to regenerate it. To display the **existing full evaluation graphs**, teammates also need `preference_ablation_summary.csv` and the registered evaluation API endpoint. A runtime CSV is needed to **rerun** runtime ablations, but not merely to **view** already saved results.

## 13. What belongs in Git

**Commit:** application and evaluation source code, dependency manifests, documentation, and small reviewed configuration files.

**Usually exclude:** virtual environments, `.env` secrets, downloaded MovieLens files, generated CSV datasets, knowledge-graph binaries, trained `.pkl`/`.pt` checkpoints, and large per-user evaluation outputs. Keep those locally or distribute them through an agreed artifact-sharing mechanism.

Ignoring a file in Git does not delete the local copy. If a teammate needs to reproduce the experiments from a fresh clone, they must download the raw dataset, regenerate the temporal data/graph, and train the models, or obtain compatible artifacts separately.

## 14. Windows/Linux notes and troubleshooting

Use your platform's PostgreSQL installer/service and virtual environment activation commands. If dependencies fail on your Python version, report the version and error to the team rather than silently upgrading model libraries: serialized models can be version-sensitive.

See [DEMO_TROUBLESHOOTING.md](DEMO_TROUBLESHOOTING.md) for additional diagnostics.

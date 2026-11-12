# Local setup — CSE 573 Movie Recommendation System

Commands assume the shell starts at the **repository root**. The working local layout has `backend/` and `frontend/` directly under that root (there is **no** `App/` prefix).

## 1. Prerequisites

- Python with `venv` and `pip` (the known working local virtualenv used Python 3.9)
- Node.js + npm
- PostgreSQL (Postgres.app, Homebrew, or platform installer)
- TMDb **v3 API key** (not the API Read Access Token)

## 2. PostgreSQL

Start PostgreSQL using your installed distribution. For macOS Postgres.app, open Postgres.app and start the server; for a Homebrew installation, use the service name corresponding to the installed version. Check:

```bash
pg_isready
createdb movie_recommendation
```

If `createdb` reports that the database already exists, continue. If it reports a connection or permission error, correct the local PostgreSQL user/server configuration. The database name must match `DATABASE_URL` below.

## 3. Backend environment

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell activation: `.venv\Scripts\Activate.ps1`.

Create `backend/.env` (never commit this file):

```dotenv
DATABASE_URL=postgresql://localhost/movie_recommendation
TMDB_API_KEY=replace_with_your_tmdb_v3_api_key
SECRET_KEY=replace_with_a_random_secret
JWT_SECRET_KEY=replace_with_a_different_random_secret
```

If your local PostgreSQL instance requires a username/password or a non-default port, adapt the URL accordingly. Generate secrets with `python -c "import secrets; print(secrets.token_hex(32))"`. If `backend/.env.example` is present, prefer its current variable names and defaults over this illustrative template.

Initialize the database if needed:

```bash
python init_db.py
```

## 4. Model/data artifacts — required for personalized recommendations

A fresh clone may not include the following **generated** files:

```text
backend/ml_models/models/itemknn.pkl
backend/ml_models/data/processed/user_history.pkl
backend/ml_models/data/processed/movies.csv
backend/ml_models/data/processed/train.csv
backend/ml_models/data/processed/test.csv
backend/ml_models/data/processed/links.csv
backend/ml_models/data/knowledge_graph/movie_kg.gpickle
```

The recent working local environment used **MovieLens 20M** and a preparation script at `backend/prepare_movielens20m.py`. The raw data directory was `data/raw/ml-20m/` (relative to repository root). The team must either share the exact trained artifacts via an agreed channel or validate and document a clean rebuild procedure. Do not claim the model is installed merely because Flask starts.

Check for artifacts from the `backend/` directory:

```bash
ls -lh ml_models/models/itemknn.pkl
ls -lh ml_models/data/processed/user_history.pkl
ls -lh ml_models/data/processed/links.csv
ls -lh ml_models/data/knowledge_graph/movie_kg.gpickle
```

**Before rebuilding:** inspect `prepare_movielens20m.py` for expected dataset paths, options, and output locations. Do not run a guessed training command or commit a 100 MB model without agreeing on distribution.

## 5. Run backend

From `backend/` with `.venv` active:

```bash
python app.py
```

The tested development configuration serves `http://127.0.0.1:8000`. If yours starts on another port, check `app.py` and update frontend API settings to match.

## 6. Frontend

In a second terminal from repository root:

```bash
cd frontend
npm install
npm start
```

Open `http://localhost:3000/demo`.

`frontend/src/api.js` defaults to `http://127.0.0.1:8000/api` and supports `REACT_APP_API_BASE_URL`. The demo also uses `REACT_APP_API_URL` for the Flask origin. If changing ports, keep both values consistent (for example, `REACT_APP_API_BASE_URL=http://127.0.0.1:8000/api` and `REACT_APP_API_URL=http://127.0.0.1:8000`). **Do not re-add** the previously problematic `proxy` entry to `frontend/package.json`.

## 7. Smoke tests

```bash
curl -s 'http://127.0.0.1:8000/api/movielens/users' | python3 -m json.tool | head -35
curl -s 'http://127.0.0.1:8000/api/movielens/users/71' | python3 -m json.tool | head -45
curl -s 'http://127.0.0.1:8000/api/recommendations?demo_user_id=71&mode=hybrid&limit=5' | python3 -m json.tool
```

Verify the final request reports `fallback: false`, `history_source: "movielens"`, and nonempty recommendations with scores and movie metadata. Test changing users on the React `/demo` page. User `100` is absent from the 5,000-user training subset and may trigger a fallback.

## 8. Notes for Windows/Linux

Use your platform's PostgreSQL service/installer and virtualenv activation commands. If the backend dependencies fail on your Python version, report the version and error to the team rather than silently upgrading model libraries: pickled models can be version-sensitive.

See [DEMO_TROUBLESHOOTING.md](DEMO_TROUBLESHOOTING.md) for diagnostics.

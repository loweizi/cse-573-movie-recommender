# CSE 573 — Movie Recommendation System

Full-stack movie recommendation application built with **React**, **Flask**, **PostgreSQL**, and a trained **MovieLens 20M** recommendation pipeline. Movie metadata and posters are enriched through **TMDb**.

> **Current status (November 2026):** The local development application has been tested with a real MovieLens-user demo, personalized recommendation responses, and TMDb posters. Other research features and performance claims from earlier drafts have **not** been revalidated.

## Start here

- **New teammate:** [START_HERE.md](START_HERE.md)
- **Full installation:** [SETUP.md](SETUP.md)
- **Demo/API troubleshooting:** [DEMO_TROUBLESHOOTING.md](DEMO_TROUBLESHOOTING.md)

## Working functionality

- React movie browsing UI and Flask API.
- PostgreSQL-backed application functionality (requires local database configuration).
- Movie metadata/posters from TMDb.
- Trained ItemKNN artifacts and graph data produced from MovieLens 20M.
- `/demo` page using **real MovieLens users** rather than fictional Sarah/James/Emma personas.
- User selection, actual training ratings (movie title, genres, rating), and recommendation-mode selection.
- Personalized recommendations with model scores and a fallback when user training history is unavailable.

**Important distinctions:** MovieLens `movieId` is not the same as a TMDb movie `id`. Demo ratings are historical training data; the new demo does **not** yet submit new ratings or retrain/rerank based on user feedback. The API accepting `hybrid` or `graph` does not by itself validate explanation fidelity or benchmark improvements.

## Repository layout

```text
backend/                         Flask application and Python requirements
  app.py
  recommendations.py             GET /api/recommendations
  recommender_service.py         Model loading and inference
  movielens_demo.py              Real MovieLens user/profile routes (new)
  prepare_movielens20m.py        Data/model preparation script
  ml_models/                     Model code and generated artifacts
frontend/                        React application
  src/pages/Demo.js              Real-user demonstration
  src/api.js                     Axios API configuration
data/                            Dataset-related files; large/raw data excluded
src/                             Existing project/research source files
```

Some files listed above were added during the recent local development work; verify that they are included in the proposed Git commit.

## Quick run

See [SETUP.md](SETUP.md) for the first-time installation, environment variables, model artifacts, and database setup.

From the repository root, in separate terminals:

```bash
cd backend
source .venv/bin/activate
python app.py
```

```bash
cd frontend
npm start
```

- Backend: `http://127.0.0.1:8000`
- Frontend: `http://localhost:3000`
- Demo: `http://localhost:3000/demo`

**Do not add a `proxy` field to `frontend/package.json` just to route API calls.** The current frontend calls `http://127.0.0.1:8000/api` directly via `frontend/src/api.js`; a previous CRA `proxy` setting caused an `allowedHosts` startup error.

## API routes used by the demo

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/movielens/users` | List users in the processed training subset |
| GET | `/api/movielens/users/<user_id>` | Real training ratings and user statistics |
| GET | `/api/recommendations?demo_user_id=71&mode=hybrid&limit=10` | Personalized recommendations and metadata |

Recommendation responses include `fallback`, `fallback_reason`, `history_source`, `mode`, and `recommendations`. For known users, `history_source` should be `movielens` and `fallback` should be `false`. User `100` is **not** in the current training subset and is useful for testing fallback behavior.

## Model and dataset distribution

The local model file `backend/ml_models/models/itemknn.pkl` is approximately **100 MB**. Do **not** commit it blindly: GitHub rejects normal Git blobs larger than 100 MiB, and binary artifacts can make repository history unwieldy even below that limit. The full MovieLens dataset, credentials, `.venv`, and `node_modules` should also stay out of normal Git commits.

**Teammate setup is not complete until the model and processed files are available.** The team must choose one documented distribution path: (a) rebuild from the MovieLens 20M dataset using the project's preparation script, after validating its inputs/dependencies; or (b) publish versioned artifacts through an approved shared location or Git LFS. Do not assume a fresh clone contains trained models.

## Next engineering tasks

- Verify and document exact model-training commands and reproducibility on a clean machine.
- Verify the graph and hybrid ranking implementations and evaluate them on held-out data.
- Add evidence-backed recommendation explanations and model comparison.
- Add optional feedback/reranking, if required by project scope.
- Improve the 5,000-user selector (search/pagination) and provide reproducible benchmark results.

## Attribution

MovieLens data: [GroupLens](https://grouplens.org/datasets/movielens/). Movie metadata: [TMDb](https://www.themoviedb.org/). This is a course project; no affiliation or endorsement is implied.

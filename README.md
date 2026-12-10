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

## Repository Organization

The repository is organized into three main categories: Data, Code,
and Evaluations. The existing directory structure is maintained to
preserve compatibility with the implementation and setup scripts.

### 1. Data

Contains the datasets, processed metadata, and knowledge graphs used
for model training, recommendation generation, and evaluation.

| Directory | Description |
|---|---|
| `data/` | Project data and supporting datasets |
| `backend/ml_models/data/processed/` | Processed MovieLens data and supplementary movie metadata |
| `backend/ml_models/data/temporal_evaluation/` | Temporal training, validation, and test datasets |
| `backend/ml_models/data/knowledge_graph/` | Constructed movie knowledge graphs |

### 2. Code

Contains the implementation of the recommendation models, personalized
reranking algorithms, backend services, frontend interface, and setup
utilities.

| Directory | Description |
|---|---|
| `backend/` | Backend API, recommendation services, and data processing |
| `backend/ml_models/` | Recommendation algorithms, preference learning, and personalized reranking |
| `backend/ml_models/models/` | Trained recommendation model artifacts |
| `frontend/` | React-based user interface and evaluation dashboard |
| `src/` | Supporting source code |
| `scripts/` | Automated setup and utility scripts |

### 3. Evaluations

Contains the experimental scripts, evaluation metrics, statistical
significance tests, and generated evaluation results.

| Directory | Description |
|---|---|
| `backend/experiments/` | Experimental scripts, ablation studies, statistical tests, and supporting data preparation utilities |
| `backend/ml_models/evaluation/` | Generated evaluation results |
| `backend/ml_models/evaluation/temporal_results/` | Temporal evaluation, multi-K ablation, and statistical significance results |

The evaluations compare ItemKNN, SASRec, GraphRAG, ItemKNN + GraphRAG,
and SASRec + GraphRAG across multiple recommendation list lengths
and personalization conditions.

### Documentation and Configuration

Additional documentation and configuration files are maintained at
the root of the repository.

| File | Description |
|---|---|
| `README.md` | Project overview and repository organization |
| `SETUP.md` | Setup and experiment reproduction instructions |
| `MODEL_SETUP.md` | Recommendation model setup instructions |
| `START_HERE.md` | Getting started guide |
| `DEMO_TROUBLESHOOTING.md` | Common demo issues and troubleshooting |
| `.gitignore` | Git file exclusion rules |
| `.vscode/` | Development environment configuration |

Some datasets, trained model weights, and generated evaluation
artifacts may need to be downloaded or generated locally.
Refer to `SETUP.md` and `MODEL_SETUP.md` for detailed instructions.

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

## API routes used by the demo

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/movielens/users` | List users in the processed training subset |
| GET | `/api/movielens/users/<user_id>` | Real training ratings and user statistics |
| GET | `/api/recommendations?demo_user_id=71&mode=hybrid&limit=10` | Personalized recommendations and metadata |

Recommendation responses include `fallback`, `fallback_reason`, `history_source`, `mode`, and `recommendations`. For known users, `history_source` should be `movielens` and `fallback` should be `false`. User `100` is **not** in the current training subset and is useful for testing fallback behavior.

## Model and dataset distribution

The local model file `backend/ml_models/models/itemknn.pkl` is approximately **100 MB**. Do **not** commit it blindly: GitHub rejects normal Git blobs larger than 100 MiB, and binary artifacts can make repository history unwieldy even below that limit. The full MovieLens dataset, credentials, `.venv`, and `node_modules` should also stay out of normal Git commits.

## Credits and Attribution

### Original Project

This project builds upon the GRAFTER-Rec movie recommendation
system developed by Arya et al. (2025) as part of CSE 573 at
Arizona State University.

- Original repository:
  [Movie Recommendation — GRAFTER-Rec](https://github.com/Sud-m/Movie_recommendation/tree/develop)
- Original authors: R. Arya, S. Masti, and S. Bhatt.

Portions of the original source code, recommendation pipeline,
knowledge graph implementation, baseline recommendation models,
and application infrastructure were retained, adapted, or
extended for this project.

We acknowledge the original authors for providing the foundation
upon which our project was developed. Credit for inherited
implementations remains with their respective original authors.

### Current Project Contributions

The Fall 2026 CSE 573 Group 7 team extended the original project
through the following contributions:

- Integration of SASRec as a sequential recommendation model.
- Integration of SASRec + GraphRAG as an additional hybrid model.
- Personalized, attribute-specific metadata-diversity reranking.
- Personalized runtime preference modeling and runtime-aware
  reranking.
- Temporal evaluation and multi-cutoff ablation experiments.
- Statistical significance testing and analysis.
- Interactive recommendation demo and evaluation dashboard.
- Repository organization, setup documentation, and system
  integration.

Project team members:

- Albert Kim
- Diya Hamada
- Ivy Lo
- Razan Daifullah H Alshehri
- Wala Aljohani

### Datasets and External Resources

- [MovieLens 20M — GroupLens](https://grouplens.org/datasets/movielens/):
  Historical movie ratings, movie metadata, and user-generated tags.
- [The Movie Database (TMDb)](https://www.themoviedb.org/):
  Supplementary movie metadata, runtime information, and posters.
- [SASRec](https://github.com/kang205/SASRec):
  Self-Attentive Sequential Recommendation, proposed by
  Wang-Cheng Kang and Julian McAuley (2018).

### AI Assistance Credit

[ChatGPT](https://chatgpt.com/) by OpenAI was used as an
AI-assisted development and documentation tool during this
project. Its assistance included code generation, refinement,
debugging, and technical documentation.

### Disclaimer

This repository was developed for educational and research
purposes as part of CSE 573 at Arizona State University.
All third-party code, datasets, models, and resources remain
subject to their respective licenses and terms of use.
No affiliation or endorsement by the referenced organizations
is implied.

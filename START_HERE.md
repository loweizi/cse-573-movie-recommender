# START HERE — Teammate onboarding

This is the entry point for anyone joining the CSE 573 movie recommender project.

## 1. Get the team's repository

```bash
git clone https://github.com/osteofelidae/cse-573-project.git
cd cse-573-project
```

The repository is private; request access from the repository owner if cloning fails. Do not replace or force-push the existing `master` branch.

## 2. Install prerequisites

- Python and `pip` (use a version compatible with `backend/requirements.txt`; Python 3.9 was used in one working local environment)
- Node.js and npm (frontend uses React 18 / Create React App)
- PostgreSQL (Postgres.app or Homebrew on macOS; native installation on Windows)
- TMDb **v3 API key** from https://www.themoviedb.org/settings/api

## 3. Configure and run

Follow [SETUP.md](SETUP.md) in order. It covers PostgreSQL, `backend/.env`, Python virtualenv, npm, model artifacts, and startup.

## 4. Verify the real-user demo

Run Flask on port **8000** and React on **3000**, then open:

`http://localhost:3000/demo`

Choose MovieLens user **71**, **77**, or **146**. The page should show actual rated movies and personalized recommendations. Change the user or recommendation mode to compare results.

Useful backend checks:

```bash
curl -s 'http://127.0.0.1:8000/api/movielens/users/71' | python3 -m json.tool
curl -s 'http://127.0.0.1:8000/api/recommendations?demo_user_id=71&mode=hybrid&limit=5' | python3 -m json.tool
```

A successful personalized response has `fallback: false` and `history_source: "movielens"`. A fallback response is **not** evidence that personalized inference worked.

## 5. Development workflow

1. Pull the latest `master` and create a feature branch.
2. Do not commit `.env`, API keys, raw datasets, virtual environments, `node_modules`, or model binaries without an agreed artifact strategy.
3. Test the relevant Flask routes and React UI before pushing.
4. Open a pull request to `master` and ask a teammate to review it.

For troubleshooting, see [DEMO_TROUBLESHOOTING.md](DEMO_TROUBLESHOOTING.md).

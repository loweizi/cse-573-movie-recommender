# Real MovieLens demo — troubleshooting

The `/demo` page now uses **real MovieLens users**. The old Sarah/James/Emma routes (`/api/demo/...`) are not part of the new demo flow.

## Expected behavior

1. Start Flask on `http://127.0.0.1:8000` and React on `http://localhost:3000`.
2. Open `http://localhost:3000/demo`.
3. Choose a MovieLens user such as **71**, **77**, or **146**.
4. View their training ratings, average rating, and personalized movie recommendations.
5. Change the user or mode (`itemknn`, `graph`, `hybrid`) and verify a new request is made.

**Note:** The page displays stored training ratings. It does not currently support saving new ratings to the trained model.

## Verify the backend

```bash
curl -i 'http://127.0.0.1:8000/api/movielens/users'
curl -s 'http://127.0.0.1:8000/api/movielens/users/146' | python3 -m json.tool
curl -s 'http://127.0.0.1:8000/api/recommendations?demo_user_id=146&mode=hybrid&limit=5' | python3 -m json.tool
```

For a known trained user, check `fallback: false`, `history_source: "movielens"`, and a nonempty `recommendations` array. User `100` is not in the current training subset; a `missing_history` fallback for that user is expected.

## Common issues

### 404 on `/api/movielens/users`

Verify `backend/movielens_demo.py` exists and its blueprint is registered in `backend/app.py` with prefix `/api/movielens`. Restart Flask after modifying routes.

### `missing_history` or unexpected trending movies

The current training data has **5,000 original MovieLens user IDs**, not IDs 1–5000. Confirm that the chosen ID exists in `backend/ml_models/data/processed/user_history.pkl`. Confirm the model and processed files are present. A fallback is not a personalized result.

### Backend fails to load model

Check `backend/ml_models/models/itemknn.pkl`, `backend/ml_models/data/processed/user_history.pkl`, and `backend/ml_models/data/processed/links.csv`. Large generated files may not be included in Git; coordinate artifact transfer/rebuild with the team.

### TMDb posters or metadata missing

Verify `backend/.env` contains a valid **TMDb v3 API key** in `TMDB_API_KEY`, restart Flask, and inspect the backend response for `poster_path`. MovieLens IDs and TMDb IDs are different; mapping uses `links.csv`.

### Frontend starts with `allowedHosts[0]` error

Remove the old `"proxy"` property from `frontend/package.json` if it has been reintroduced. The working frontend uses explicit API URLs in `frontend/src/api.js`.

### CORS / network error

Check Flask on **8000**, React on **3000**, and browser DevTools → Network. `REACT_APP_API_BASE_URL` should include `/api`; `REACT_APP_API_URL` should be the Flask origin without `/api`. Restart React after editing environment variables.

### Database connection fails

Check PostgreSQL is running (`pg_isready`), the database `movie_recommendation` exists, and `DATABASE_URL` matches your local credentials and port.

### Recommendation modes appear identical

Check the backend's mode dispatch and ranking implementation before assuming the models are equivalent. The `mode` response field alone does not establish graph contribution.

## Reporting a problem

Include OS, Python/Node versions, requested endpoint, HTTP status, `fallback`/`fallback_reason`, and relevant **redacted** logs. Never share `.env` contents, database passwords, or TMDb keys.

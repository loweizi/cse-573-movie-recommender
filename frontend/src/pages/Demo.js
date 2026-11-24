
import React, { useEffect, useState } from 'react';
import axios from 'axios';
import { moviesAPI } from '../api';
import EvaluationDashboard from '../components/EvaluationDashboard';

const API_URL = process.env.REACT_APP_API_URL || 'http://127.0.0.1:8000';

const Demo = () => {
  const [users, setUsers] = useState([]);
  const [selectedUser, setSelectedUser] = useState(71);
  const [profile, setProfile] = useState(null);
  const [recommendations, setRecommendations] = useState([]);
  const [mode, setMode] = useState('hybrid');
  const [preferenceEffect, setPreferenceEffect] = useState('both');
  const [learnedPreferences, setLearnedPreferences] = useState(null);
  const [actualMode, setActualMode] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [fallback, setFallback] = useState(false);
  const [evaluation, setEvaluation] = useState(null);
  const [evaluationError, setEvaluationError] = useState(null);
  const [evaluationLoading, setEvaluationLoading] = useState(false);
  const [evaluationModel, setEvaluationModel] = useState('ItemKNN + GraphRAG');

  const loadEvaluation = async () => {
    setEvaluationLoading(true);
    setEvaluationError(null);
    try {
      const [legacy, multiK, significance] = await Promise.allSettled([
        axios.get(`${API_URL}/api/recommendations/evaluation`),
        axios.get(`${API_URL}/api/recommendations/evaluation/multi-k`),
        axios.get(`${API_URL}/api/recommendations/evaluation/significance`)
      ]);
      const legacyData = legacy.status === 'fulfilled' ? legacy.value.data : null;
      const multiData = multiK.status === 'fulfilled' ? multiK.value.data : null;
      const legacyRows = Array.isArray(legacyData?.results)
        ? legacyData.results.map(row => ({ ...row, k: 10 }))
        : [];
      const multiRows = multiData?.available && Array.isArray(multiData.results)
        ? multiData.results : [];
      // Multi-K values take precedence for matching model/effect/K; legacy
      // K=10 data remains available for models absent from the multi-K run.
      const byKey = new Map();
      legacyRows.forEach(row => byKey.set(`${row.model}|${row.effect}|${row.k}`, row));
      multiRows.forEach(row => byKey.set(`${row.model}|${row.effect}|${row.k}`, row));
      const results = [...byKey.values()];
      setEvaluation({
        available: results.length > 0,
        results,
        significance: significance.status === 'fulfilled' ? significance.value.data : null,
        message: multiData?.message || legacyData?.message
      });
      if (legacy.status === 'rejected' && multiK.status === 'rejected') {
        throw new Error('Both evaluation endpoints failed');
      }
    } catch (err) {
      setEvaluationError('Could not load offline evaluation results.');
    } finally {
      setEvaluationLoading(false);
    }
  };

  useEffect(() => { loadEvaluation(); }, []);

  useEffect(() => {
    const fetchUsers = async () => {
      try {
        const response = await axios.get(
          `${API_URL}/api/movielens/users`
        );
        setUsers(response.data.users || []);
      } catch (err) {
        console.error('Unable to load MovieLens users:', err);
        setError('Unable to load MovieLens users.');
      }
    };

    fetchUsers();
  }, []);

  useEffect(() => {
    let cancelled = false;

    const fetchData = async () => {
      setLoading(true);
      setError(null);
      setProfile(null);
      setRecommendations([]);
      setLearnedPreferences(null);

      try {
        const [profileResponse, recommendationResponse] =
          await Promise.all([
            axios.get(
              `${API_URL}/api/movielens/users/${selectedUser}`
            ),
            moviesAPI.getRecommendations({
              mode,
              limit: 10,
              demoUserId: selectedUser,
              preferenceEffect
            })
          ]);

        if (cancelled) return;

        setProfile(profileResponse.data);
        setActualMode(recommendationResponse.data.mode || null);
        setLearnedPreferences(recommendationResponse.data.learned_preferences || null);
        setRecommendations(
          recommendationResponse.data.recommendations || []
        );
        setFallback(
          recommendationResponse.data.fallback || false
        );
      } catch (err) {
        if (!cancelled) {
          console.error(err);
          setError('Unable to load MovieLens recommendations.');
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    };

    fetchData();

    return () => {
      cancelled = true;
    };
  }, [selectedUser, mode, preferenceEffect]);

  return (
    <div className="min-h-screen bg-[#141414] text-white px-6 py-10">
      <div className="max-w-7xl mx-auto">

        <h1 className="text-4xl font-bold mb-2">
          Movie Recommendation Demo
        </h1>

        <p className="text-neutral-400 mb-8">
          Personalized recommendations using real MovieLens
          ratings and our trained recommendation model.
        </p>

        <div className="bg-neutral-800 rounded-xl p-6 mb-8">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">

            <div>
              <label className="block text-sm mb-2 text-neutral-300">
                MovieLens User
              </label>

              <select
                value={selectedUser}
                onChange={(e) =>
                  setSelectedUser(Number(e.target.value))
                }
                className="w-full bg-neutral-900 border border-neutral-600 rounded-lg p-3"
              >
                {users.map((user) => (
                  <option key={user.id} value={user.id}>
                    User {user.id} ({user.rating_count} ratings)
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-sm mb-2 text-neutral-300">
                Recommendation Algorithm
              </label>

              <select
                value={mode}
                onChange={(e) => setMode(e.target.value)}
                className="w-full bg-neutral-900 border border-neutral-600 rounded-lg p-3"
              >
                <option value="itemknn">ItemKNN</option>
                <option value="sasrec">SASRec</option>
                <option value="graph">Graph</option>
                <option value="hybrid">Hybrid</option>
              </select>
            </div>

          </div>
          <div className="mt-6">
            <label htmlFor="preference-effect" className="block text-sm mb-2 text-neutral-300">
              Preference Reranking (Ablation Test)
            </label>
            <select
              id="preference-effect"
              value={preferenceEffect}
              onChange={(e) => setPreferenceEffect(e.target.value)}
              className="w-full bg-neutral-900 border border-neutral-600 rounded-lg p-3"
            >
              <option value="baseline">Baseline — No Preference Reranking</option>
              <option value="diversity">Diversity Only</option>
              <option value="runtime">Movie Runtime Only</option>
              <option value="both">Diversity + Movie Runtime</option>
            </select>
            <p className="text-xs text-neutral-400 mt-2">
              All four settings use the same underlying model and candidate pool.
              Preferences are learned from movie history; runtime means movie length.
            </p>
          </div>
        </div>

        {error && (
          <div className="bg-red-900/30 border border-red-600 rounded-lg p-4 mb-6">
            {error}
          </div>
        )}

        {loading && (
          <p className="text-neutral-400 mb-6">
            Loading recommendations...
          </p>
        )}

        {learnedPreferences && (
          <div className="bg-neutral-800 rounded-xl p-6 mb-8">
            <h2 className="text-xl font-semibold mb-3">Learned Preference Profile</h2>
            <p className="text-sm text-neutral-400 mb-4">
              Based on {learnedPreferences.positive_movie_count} historical movies
              ({learnedPreferences.feedback_source === 'explicit_ratings'
                ? 'positive training ratings' : 'implicit watch history; ratings unavailable'}).
            </p>
            <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
              {['genre', 'tag', 'decade'].map((attr) => (
                <div key={attr} className="bg-neutral-900 rounded-lg p-4">
                  <p className="text-sm text-neutral-400 capitalize">{attr} diversity</p>
                  <p className="text-2xl font-semibold">
                    {learnedPreferences.diversity[attr] == null
                      ? 'N/A' : `${Math.round(learnedPreferences.diversity[attr] * 100)}%`}
                  </p>
                </div>
              ))}
              <div className="bg-neutral-900 rounded-lg p-4">
                <p className="text-sm text-neutral-400">Preferred movie runtime</p>
                <p className="text-2xl font-semibold">
                  {learnedPreferences.runtime_mean == null
                    ? 'N/A' : `${Math.round(learnedPreferences.runtime_mean)} min`}
                </p>
                <p className="text-xs text-neutral-400 mt-1">
                  {learnedPreferences.runtime_sample_size} movies with runtime data
                </p>
              </div>
            </div>
          </div>
        )}

        {profile && (
          <div className="mb-10">
            <h2 className="text-2xl font-bold mb-4">
              MovieLens User {profile.user_id}
            </h2>

            <div className="flex gap-6 text-neutral-300 mb-5">
              <span>{profile.rating_count} rated movies</span>
              <span>
                Average rating: {profile.average_rating} / 5
              </span>
            </div>

            <h3 className="text-xl font-semibold mb-3">
              User's Rated Movies
            </h3>

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
              {profile.ratings.slice(0, 12).map((movie) => (
                <div
                  key={movie.movieId}
                  className="bg-neutral-800 rounded-lg p-4"
                >
                  <p className="font-semibold">{movie.title}</p>
                  <p className="text-sm text-neutral-400 mt-1">
                    {movie.genres.join(', ')}
                  </p>
                  <p className="text-yellow-400 mt-2">
                    ★ {movie.rating} / 5
                  </p>
                </div>
              ))}
            </div>
          </div>
        )}

        <div>
          <h2 className="text-2xl font-bold mb-5">
            Personalized Recommendations
          </h2>

          {actualMode && <p className="text-neutral-400 text-sm mb-4">Model used: {actualMode}</p>}
          {fallback && (
            <p className="text-yellow-400 mb-4">
              No training history available. Showing fallback movies.
            </p>
          )}

          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-5 gap-5">
            {recommendations.map((movie) => (
              <div
                key={movie.id}
                className="bg-neutral-800 rounded-lg overflow-hidden"
              >
                {movie.poster_path && (
                  <img
                    src={`https://image.tmdb.org/t/p/w500${movie.poster_path}`}
                    alt={movie.title}
                    className="w-full h-64 object-cover"
                  />
                )}

                <div className="p-3">
                  <h3 className="font-semibold">{movie.title}</h3>

                  <p className="text-neutral-400 text-sm">
                    {movie.release_date?.slice(0, 4)}
                  </p>

                  {movie.score != null && (
                    <p className="text-green-400 mt-2">
                      Model score: {movie.score.toFixed(3)}
                    </p>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>

        <EvaluationDashboard
          evaluation={evaluation}
          loading={evaluationLoading}
          error={evaluationError}
          onRefresh={loadEvaluation}
        />

      </div>
    </div>
  );
};

export default Demo;

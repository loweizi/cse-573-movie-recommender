"""Run from backend/: python -m unittest discover -s tests -p test_preference_ablation.py"""
import unittest
from ml_models.preference_learner import learn_preferences, runtime_compatibility
from ml_models.diversity_reranker import rerank_personalized


class PreferenceAblationTests(unittest.TestCase):
    def setUp(self):
        self.features = {
            1: {'genres': {'Action'}, 'tags': {'hero'}, 'decades': {2000}},
            2: {'genres': {'Action'}, 'tags': {'hero'}, 'decades': {2000}},
            3: {'genres': {'Drama'}, 'tags': {'family'}, 'decades': {1990}},
            4: {'genres': {'Comedy'}, 'tags': {'humor'}, 'decades': {2010}},
        }
        self.runtimes = {1: 90, 2: 95, 3: 140, 4: 145}
        self.profile = learn_preferences([1, 3, 4], self.features,
                                         ratings={1: 5, 3: 4.5, 4: 5},
                                         runtimes=self.runtimes)

    def test_profile_and_runtime(self):
        self.assertEqual(self.profile['feedback_source'], 'explicit_ratings')
        self.assertGreater(self.profile['diversity']['genre'], 0)
        self.assertEqual(self.profile['runtime_sample_size'], 3)
        self.assertGreater(runtime_compatibility(self.profile['runtime_mean'], self.profile), 0.99)

    def test_four_modes(self):
        ids = [1, 2, 3, 4]
        scores = [1.0, 0.95, 0.90, 0.85]
        outcomes = {}
        for effect in ('baseline', 'diversity', 'runtime', 'both'):
            if effect == 'baseline':
                ranked = ids[:3]
            else:
                ranked, values = rerank_personalized(
                    ids, scores, self.features, self.profile,
                    runtimes=self.runtimes, limit=3,
                    use_diversity=effect in ('diversity', 'both'),
                    use_runtime=effect in ('runtime', 'both'))
                self.assertEqual(len(values), 3)
            self.assertEqual(len(ranked), 3)
            self.assertEqual(len(set(ranked)), 3)
            outcomes[effect] = ranked
        self.assertEqual(outcomes['baseline'], [1, 2, 3])

    def test_runtime_disabled_ignores_runtime_map(self):
        args = ([1, 2, 3], [1, .9, .8], self.features, self.profile)
        a, _ = rerank_personalized(*args, runtimes={1: 90}, limit=3,
                                   use_runtime=False, use_diversity=True)
        b, _ = rerank_personalized(*args, runtimes={1: 300}, limit=3,
                                   use_runtime=False, use_diversity=True)
        self.assertEqual(a, b)


if __name__ == '__main__':
    unittest.main()

import tempfile
import unittest
from pathlib import Path
from ml_models.movie_credits import extract_credits, load_credits
from ml_models.preference_learner import learn_preferences
from ml_models.diversity_reranker import rerank_personalized

class MovieCreditsTests(unittest.TestCase):
    def test_extract(self):
        data = {'credits': {'crew': [{'id': 1, 'job': 'Director'}, {'id': 2, 'job': 'Writer'}],
                            'cast': [{'id': 9, 'order': 1}, {'id': 8, 'order': 0}]}}
        self.assertEqual(extract_credits(data), {'directors': {1}, 'actors': {8, 9}})

    def test_csv(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'credits.csv'
            path.write_text('movieId,directors,actors\n1,2|3,4|5\n')
            self.assertEqual(load_credits(path)[1]['directors'], {2, 3})

    def test_rerank_and_missing(self):
        features = {1: {'directors': {10}, 'actors': {20}},
                    2: {'directors': {10}, 'actors': {20}},
                    3: {'directors': {11}, 'actors': {21}}}
        profile = learn_preferences([1, 3], features, ratings={1: 5, 3: 5})
        self.assertEqual(profile['diversity']['director'], 1.0)
        result, _ = rerank_personalized([1, 2, 3], [1, .99, .98], features, profile, limit=3)
        self.assertEqual(set(result), {1, 2, 3})
        self.assertIsNone(learn_preferences([1, 3], {1: {}, 3: {}})['diversity']['actor'])

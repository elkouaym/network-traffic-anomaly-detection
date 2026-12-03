import unittest

from pandas.testing import assert_frame_equal
from detector import evaluate, generate


class DetectorTests(unittest.TestCase):
    def test_reproducibility(self):
        a, b = generate(42)
        c, d = generate(42)
        assert_frame_equal(a, c)
        assert_frame_equal(b, d)
        self.assertFalse(b.equals(generate(43)[1]))

    def test_split_and_injection(self):
        train, test = generate()
        self.assertLess(train.index.max(), test.index.min())
        self.assertEqual(len(train), 600)
        self.assertTrue(train.scenario.eq('routine').all())
        self.assertEqual(test.scenario.value_counts().to_dict(),
                         {'routine': 180, 'upload burst': 10, 'slow response': 10})

    def test_evaluation(self):
        test, matrix, metrics = evaluate()
        tn, fp, fn, tp = matrix.ravel()
        self.assertEqual(tp + fn, 20)
        self.assertEqual(tn + fp, 180)
        self.assertEqual(test.alert.sum(), tp + fp)
        self.assertGreater(tp, 0)
        for actual, expected in zip(metrics, (tp/(tp+fp), tp/20, 2*tp/(2*tp+fp+fn))):
            self.assertAlmostEqual(actual, expected)


if __name__ == '__main__':
    unittest.main()

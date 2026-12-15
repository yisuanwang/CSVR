import unittest

from benchmarks.four_player import colors, transfer


class FourPlayerTables(unittest.TestCase):
    def test_paired_color(self):
        results = dict(colors())
        self.assertEqual(len(results), 8)
        self.assertEqual([round(v, 1) for v in results["native-441"]],
                         [99.8, 54.4, 19.6, 50.0, 93.3, 54.3])
        self.assertLessEqual(dict(colors(0.45))["native-441"][-1],
                             dict(colors(0.25))["native-441"][-1])
        with self.assertRaises(ValueError):
            dict(colors(0.5))

    def test_selection_and_repeat_stay_separate(self):
        results = dict(transfer())
        self.assertEqual(len(results), 11)
        self.assertEqual([round(results[f"{group}-rgb"][4], 2)
                          for group in ("select", "transfer", "repeat")],
                         [93.08, 91.20, 93.56])

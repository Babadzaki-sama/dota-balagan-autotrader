import unittest
from autotrader.catalog import BASE, SPECIAL, EVENT, recipes, suggestion


class CatalogTests(unittest.TestCase):
    def test_references(self):
        self.assertEqual(len(BASE), 208)
        self.assertEqual(len(EVENT["antiques"]), 26)
        self.assertEqual(len(EVENT["intermediates"]), 7)
        for name, entry in [*BASE.items(), *SPECIAL.items()]:
            for variant in entry["recipes"]:
                self.assertIsInstance(variant["has_recipe"], bool)
                self.assertTrue(variant["parts"])
                for part in variant["parts"]:
                    self.assertIn(part, BASE.keys() | SPECIAL.keys(), name)

    def test_variants_and_counts(self):
        self.assertEqual(suggestion("PIPE OF INSIGHT"), (3, True))
        self.assertEqual(suggestion("phase boots"), (3, False))
        self.assertEqual(suggestion("Vambrace"), (2, True))
        self.assertEqual(suggestion("Trident"), (None, True))
        self.assertEqual(suggestion("unknown"), (None, None))
        self.assertEqual(recipes("Desolator")[0]["parts"].count("Mithril Hammer"), 2)
        self.assertIn("Crystalys", recipes("Khanda")[0]["parts"])
        self.assertIn("Soul Booster", recipes("Khanda", midway=False)[0]["parts"])

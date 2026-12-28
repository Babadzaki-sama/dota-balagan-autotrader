import unittest

from autotrader.inventory import simulate
from autotrader.shop import Offer, Purchase, choose, next_action, purchase_for


class PurchaseTests(unittest.TestCase):
    def test_generic_routes(self):
        for n in range(1, 7):
            for native in (True, False):
                with self.subTest(n=n, native=native):
                    offer = Offer("Тестовый предмет", 100, n, has_recipe=native)
                    direct = purchase_for(offer.has_recipe) == Purchase.DIRECT
                    frames = list(simulate(n, direct))
                    self.assertEqual(sum("Нажать на строку" in m for m, _, _ in frames), int(not native))
                    self.assertEqual(sum("Прокрутить" in m for m, _, _ in frames), int(not native and n > 4))
                    self.assertEqual([i for m, i, _ in frames if "→" in m], [*range(1, n+1), 7])
                    self.assertEqual(frames[-1][2], {})

    def test_no_extra_purchase(self):
        for mode in Purchase:
            self.assertEqual(next_action(mode, changed=True, parts_owned=True,
                                         scroll_visible=True, scroll_price=0), "complete")
        for price in (None, 675):
            self.assertEqual(next_action(Purchase.DIRECT, changed=False, parts_owned=True,
                                         scroll_visible=True, scroll_price=price), "stop")
        self.assertEqual(next_action(Purchase.DIRECT, changed=False, parts_owned=True,
                                     scroll_visible=True, scroll_price=0, clicked=True), "stop")

    def test_incomplete_purchase_never_sells(self):
        for options in (dict(hidden=True, reveal=False), dict(lock_ok=False), dict(changed=False)):
            frames = list(simulate(3, True, **options))
            self.assertTrue(frames[-1][0].startswith("Стоп"))
            self.assertFalse(any("Продать" in m for m, _, _ in frames))

    def test_owned_is_not_available(self):
        offers = [Offer("A", 3975, 3), Offer("B", 0, 3, owned=True),
                  Offer("C", 2088, 3, owned=True), Offer("D", 4050, 3)]
        self.assertEqual(choose(offers, 4000), 0)

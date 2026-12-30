"""F5 → F6 screenshots, with deterministic frames and no desktop interaction."""
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from autotrader.app import App
from autotrader.play import Live
from autotrader.shop import Offer
from autotrader.vision import Reading


class SweepTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch('autotrader.snapshots.ROOT', self.root))
        for fn, value in [('inventory_offset', 0), ('personal_slots', frozenset()),
                          ('occupied_slots', frozenset()), ('changed_slots', set())]:
            self.enterContext(patch('autotrader.play.' + fn, return_value=value))
        self.app = Mock(spec=App)
        self.app.bus = Queue()
        self.app.stop = Event()
        self.app.auto_sweep = Event()
        self.app.reader = None
        self.app.busy = True
        self.app.root = Mock()
        self.app.root.grab_current.return_value = None
        self.app.keys = set()
        self.app.mode = Mock()

    def simulate(self, *, once=False, switch=True, grouped=False, fail_balance=False):
        self.rolls = 0
        self.frames = 0

        def frame(control):
            self.frames += 1
            # After each sweep the first column is pinned. After sweep 2 all are pinned.
            offers = tuple(Offer('Crystalys', 2500, 2, has_recipe=True,
                                 pinned=self.rolls >= 7 or (self.rolls and i == 0))
                           for i in range(4))
            a = np.zeros((1080,1920,3), dtype=np.uint8)
            a[300,350,0] = self.rolls
            gold = 1000 if fail_balance and self.rolls >= 4 else 99999
            return a, Reading(offers, gold, (0,0))

        def buy(control, initial, before, index, occupied):
            self.rolls += 1
            control.previous_gold = before.gold
            if self.rolls == 1 and not once and switch:
                App.hotkeys(self.app, {6}, True)
            return 'Crystalys'

        def group(control, indices):
            control.prepare([j == indices[0] for j in range(4)])
            self.rolls += len(indices)
            return [(i,'Crystalys') for i in indices]

        with patch.object(Live, 'frame', frame), patch.object(Live, 'single', buy), \
                patch.object(Live, 'group', group), patch('autotrader.play.capture') as grab:
            App.run(self.app, once, [True]*4, .125, 0, False, grouped=grouped)
            grab.assert_not_called()
        return sorted(self.root.glob('.dev/augment_log/f5-f6_*/*.png'))

    def test_auto_saves_one_verified_frame_after_each_pass(self):
        for grouped in (False, True):
            with self.subTest(grouped=grouped):
                self.app.keys = set()
                self.app.auto_sweep.clear()
                files = self.simulate(grouped=grouped)
                self.assertEqual(self.rolls, 7)
                self.assertEqual(self.frames, 9 if grouped else 13)
                self.assertEqual(len(files), 2)
                for file, expected in zip(files, (4,7)):
                    with Image.open(file) as im:
                        self.assertEqual(im.size, (1920,1080))
                        self.assertEqual(im.getpixel((350,300))[0], expected)
                    file.unlink()

    def test_standalone_modes_do_not_record(self):
        self.assertEqual(self.simulate(once=True), [])
        self.assertEqual(self.simulate(switch=False), [])
        self.assertFalse((self.root/'.dev').exists())

    def test_failed_sale_is_not_recorded(self):
        self.assertEqual(self.simulate(fail_balance=True), [])
        self.assertEqual(self.rolls, 4)

    def test_disk_error_does_not_interrupt_trading(self):
        (self.root/'.dev').touch()
        self.assertEqual(self.simulate(), [])
        self.assertEqual(self.rolls, 7)
        errors = [v for k,v in self.app.bus.queue if k == 'log' and 'Запись снимков отключена' in v]
        self.assertEqual(len(errors), 1)

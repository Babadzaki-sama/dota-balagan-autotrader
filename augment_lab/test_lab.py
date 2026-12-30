"""Run from the repository root with python -m unittest augment_lab.test_lab."""
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from . import AugmentScanner
from .calibrate import samples, HERE
from .recognition import Bank

# Independent visual annotation. Each token is column, visible row, rarity; X
# marks a small red line attached to the previous positive rather than a card.
LAYOUT = {
    '150211': '12e 21c 21X 22c 23e 31c 32c 41c',
    '160351': '11c 11X 12c 22c 42c 42X',
    '162111': '11u 11X 21u 21X 42c 43l',
    '162127': '11u 11X 13u 13X 42c 43l',
    '173028': '12u 21e 22u 32e 43r',
    '173042': '12u 21e 22u 32e 42c',
    '195535': '12e 21c 22c 32e 33c 41c 41X 42e 43c',
    'lock 1': '11e 22l 32u 32X 41c',
}
for duplicate, original in [('160356','160351'), ('160400','160351'), ('162133','162127'), ('lock 2','lock 1')]:
    LAYOUT[duplicate] = LAYOUT[original]


class Database(unittest.TestCase):
    def test_coverage_and_identity(self):
        db = json.loads((HERE/'hero_augments.json').read_text('utf8'))
        self.assertEqual(len(db['heroes']), 31)
        groups = [g for h in db['heroes'].values() for a in h['abilities'].values() for g in a]
        self.assertEqual(len(groups), 555)
        self.assertEqual(sum(len(g['effects']) for g in groups), 824)
        self.assertEqual(len(db['souvenirs']), 184)
        self.assertEqual({k for h in db['heroes'].values() for k in h['souvenirs']}, set(db['souvenirs']))
        sg = [g for s in db['souvenirs'].values() for g in s['augments']]
        self.assertEqual(len(sg), 238)
        self.assertEqual(len({g['id'] for g in sg+groups}), 793)
        for g in sg + groups:
            self.assertTrue(g['effects'])
            for e in g['effects']:
                self.assertEqual(len(e['values']), 4)
                self.assertTrue(all(isinstance(v, (float,int)) for v in e['values']))
                if 'alternate_values' in e:
                    self.assertEqual(len(e['alternate_values']), 4)
        self.assertEqual(len(db['eldritch_per_step']), 11)
        self.assertEqual(len(db['shared']), 5)

    def test_wrong_scene(self):
        with self.assertRaises(ValueError):
            AugmentScanner().scan(np.zeros((1080,1920,3), dtype='uint8'))

    def test_synthetic_void_spirit_labels(self):
        # Text rendered locally, not an independent game screenshot.
        from PIL import ImageDraw, ImageFont
        try:
            title = ImageFont.truetype('segoeuib.ttf', 14)
            label = ImageFont.truetype('segoeuib.ttf', 12)
        except OSError:
            self.skipTest('Нет Segoe UI Bold')
        recognizer = AugmentScanner().recognizer
        for name, line, expected in [
            ('DISSIMILATE', 'DAMAGE: +125', 'dissimilate.damage'),
            ('AETHER REMNANT', 'УРОН: +100', 'aether_remnant.damage'),
            ('ASTRAL STEP', 'CHARGE RESTORE TIME: -8%', 'astral_step.charge_restore_time'),
            ('RESONANT PULSE', 'DAMAGE: +100', 'resonant_pulse.damage')
        ]:
            image = Image.new('RGB', (246, 65), (23, 56, 35))
            draw = ImageDraw.Draw(image)
            draw.text((8, 4), name, fill=(192, 196, 204), font=title)
            draw.text((8, 27), line, fill='white', font=label)
            _, key, _, _ = recognizer.read(np.asarray(image), 'common', 'void_spirit')
            self.assertEqual(key, 'void_spirit.'+expected)


@unittest.skipUnless(samples(), 'Нет локальных кадров .dev/assets')
class Frames(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.engine = AugmentScanner(cls.tmp.name)
        cls.frames = {}
        for p in samples():
            with Image.open(p) as im:
                cls.frames[p.stem[-6:]] = np.asarray(im.convert('RGB'))

    def test_layout_and_webp(self):
        for name, expected in LAYOUT.items():
            with self.subTest(name):
                a = self.frames[name]
                buf = io.BytesIO()
                Image.fromarray(a).save(buf, 'WEBP', quality=80)
                with Image.open(buf) as im:
                    compressed = np.asarray(im.convert('RGB'))
                ids = None
                for frame in (a, compressed):
                    items = self.engine.scan(frame).augments
                    layout = ' '.join(str(c.column)+str(c.row)+('X' if c.attached_penalty else c.rarity[0])
                                      for c in items)
                    self.assertEqual(layout, expected)
                    self.assertTrue(all(c.augment_id and c.method != 'partial' for c in items))
                    keys = [c.augment_id for c in items]
                    if ids is None:
                        ids = keys
                    self.assertEqual(keys, ids)

    def test_ownership_and_binding(self):
        r = self.engine.scan(self.frames['195535'])
        self.assertEqual([(x.column,x.row) for x in r.augments if x.owned], [(3,3)])
        self.assertEqual(r.augments[4].augment_id, 'oracle.purifying_flames.heal_per_second')
        self.assertEqual(r.augments[5].augment_id, 'oracle.purifying_flames.cooldown')
        self.assertEqual(r.augments[6].header_box, r.augments[5].header_box)
        self.assertEqual(r.augments[6].augment_id, 'eldritch.spell_amp_pct')
        self.assertNotEqual(r.augments[1].augment_id, r.augments[2].augment_id)
        json.dumps(self.engine.export(r))

    def test_cache_and_changes(self):
        a = self.frames['195535'].copy()
        one = self.engine.scan(a)
        two = self.engine.scan(a)
        self.assertEqual(two.cached_columns, 4)
        self.assertTrue(self.engine.compare(one, two).stable)
        a[281:848, 231:477] = 0
        three = self.engine.scan(a)
        self.assertEqual(three.cached_columns, 3)
        self.assertFalse(self.engine.compare(two, three).stable)
        self.assertFalse(any(c.column == 1 for c in three.augments))
        wrong = self.engine.scan(a, 'lina')
        self.assertEqual(wrong.cached_columns, 0)
        self.assertTrue(all(c.method == 'hero_mismatch' for c in wrong.augments if c.title))

    def test_partial_and_unknown(self):
        a = self.frames['195535'].copy()
        r = self.engine.scan(a)
        target = r.augments[1]
        x, y, right, _ = target.box
        cut = self.engine.scan(a[:y+47])
        self.assertTrue(any(c.method == 'partial' and not c.augment_id for c in cut.augments))
        a[y+4:y+22, x+7:x+183] = 0
        c = self.engine.scan(a).augments[1]
        self.assertEqual(c.method, 'unknown')
        self.assertFalse(c.augment_id)

    def test_souvenir_and_filter(self):
        r = self.engine.scan(self.frames['lock 2'], 'oracle')
        self.assertEqual(r.augments[1].augment_id, 'souvenir.wheel_of_fortune.crit_multiplier')
        self.assertEqual(r.augments[2].augment_id, 'souvenir.flameweaver_s_spark.efficacy_pct')
        self.assertEqual(self.engine.export(r)['augments'][1]['reference_values']['crit_multiplier']['value'], 200)

    def test_learning_and_reload(self):
        with tempfile.TemporaryDirectory() as folder:
            engine = AugmentScanner(folder)
            # Use a modified label absent from the built-in bank.
            a = self.frames['195535'].copy()
            card = engine.scan(a).augments[1]
            x, y, right, _ = card.box
            a[y+4:y+22,x+8:x+120] = a[y+4:y+22,x+8:x+120][:,::-1].copy()
            self.assertFalse(engine.scan(a).augments[1].augment_id)
            path = engine.learn(a, card, card.augment_id)
            self.assertEqual(path.parent, Path(folder))
            self.assertEqual(AugmentScanner(folder).scan(a).augments[1].augment_id, card.augment_id)
            with self.assertRaises(ValueError):
                engine.learn(a, card, 'eldritch.damage')

    def test_no_photo_bank(self):
        engine = AugmentScanner(self.tmp.name)
        engine.recognizer.titles = engine.recognizer.effects = engine.recognizer.prefixes = Bank([])
        r = engine.scan(self.frames['173042'])
        self.assertEqual(r.augments[0].augment_id, 'invoker.chaos_meteor.cooldown')
        self.assertEqual(r.augments[2].augment_id, 'invoker.tornado.cooldown')
        self.assertEqual(r.augments[-1].augment_id, 'invoker.alacrity.cooldown')


if __name__ == '__main__':
    unittest.main()

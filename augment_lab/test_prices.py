"""Regression checks for the offline lab and the local screenshot journal."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .calibrate import samples
from .geometry import CENTERS, layout
from .journal import Journal, reindex
from .prices import current_price, discount, normalize
from .scanner import AugmentScanner


class Numbers(unittest.TestCase):
    def test_unreadable_is_not_free(self):
        self.assertIsNone(current_price(np.zeros((46,246,3), 'uint8')))
        self.assertEqual(discount(np.zeros((21,80,3), 'uint8')), (False, None))
        green = np.full((21,80,3), (36,107,48), 'uint8')
        self.assertEqual(discount(green), (True, None))

    def test_two_digit_badges_synthetic(self):
        try:
            font = ImageFont.truetype('segoeuib.ttf', 23)
        except OSError:
            self.skipTest('Нет Segoe UI Bold')
        glyphs = []
        for n in range(10):
            image = Image.new('L', (38,38))
            ImageDraw.Draw(image).text((2,2), str(n), 255, font=font)
            glyphs.append(normalize(np.array(image), (6,7)))
        badge = np.full((21,80,3), (39,111,48), dtype=np.uint8)
        badge[6:13,9:49:2] = 255
        badge[6:13,65:72:2] = 255
        for n in range(10,100):
            pair = np.column_stack([glyphs[n//10], glyphs[n%10]])
            badge[6:13,53:65] = (60+195*pair)[:,:,None]
            self.assertEqual(discount(badge), (True,n))

    def test_no_guess_if_grid_is_lost(self):
        a = np.zeros((1080,1920,3), 'uint8')
        for x in CENTERS[1:]:
            a[254:266,x+43:x+63] = (249,191,33)
        with self.assertRaises(ValueError):
            layout(a)
        for x in CENTERS:
            a[153:162,x-3:x+3] = 244
        self.assertEqual(layout(a), (CENTERS, (0,0)))


def read(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB')).copy()


@unittest.skipUnless(samples(), 'Нет локальных кадров .dev/assets')
class OriginalShop(unittest.TestCase):
    def test_red_yellow_and_owned(self):
        scanner = AugmentScanner()
        frames = {p.stem[-6:]: p for p in samples()}
        result = scanner.scan(read(frames['150211']))
        self.assertEqual([p.current_price for p in result.components],
                         [1200,450,250,900,700,188,1250,700,950,700])
        self.assertEqual([p.discount_percent for p in result.components if p.has_discount], [25])
        result = scanner.scan(read(frames['162127']))
        self.assertEqual(sum(p.owned for p in result.components), 4)
        self.assertTrue(all(p.owned == (p.current_price is None) for p in result.components))


    def shop(self):
        # Original screenshots omit a few blank pixels along the right/bottom edges.
        src = read(next(p for p in samples() if p.stem.endswith('160400')))
        frame = np.zeros((1080,1920,3), 'uint8')
        frame[:src.shape[0],:src.shape[1]] = src
        return frame

    def test_current_only_and_cache(self):
        scanner = AugmentScanner()
        a = self.shop()
        r = scanner.scan(a)
        c = r.components[6]
        self.assertEqual((c.column,c.row,c.current_price,c.discount_percent), (3,3,338,25))
        self.assertEqual(scanner.scan(a).cached_columns, 4)
        x,y,_,_ = c.header_box
        a[y-16:y+5,x+165:x+245] = 0
        other = scanner.scan(a)
        self.assertEqual(other.cached_columns, 3)
        self.assertFalse(scanner.compare(r, other).stable)
        self.assertEqual(other.components[6].current_price, 338)
        self.assertFalse(other.components[6].has_discount)
        a[y+22:y+44,x+96:x+215] = 0
        self.assertIsNone(current_price(a[y:y+46,x:x+246]))

    def test_journal_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            log = Journal(folder, limit=2)
            a = self.shop()
            record = log.record(a, 'test')
            self.assertIsNone(log.record(a, 'duplicate'))
            self.assertEqual(record['column_count'], 4)
            self.assertEqual(record['gold'], 1040)
            self.assertEqual(record['offers'][2]['price'], 2388)
            self.assertEqual([p['current_price'] for p in record['components']],
                             [1250,700,900,1150,975,450,338,1000,950])
            self.assertEqual(reindex(folder=folder), 1)
            index = json.loads((folder/'index.json').read_text('utf8'))
            self.assertEqual(index[0]['time'], record['time'])
            self.assertEqual(index[0]['prices'][6]['discount_percent'], 25)
            self.assertEqual(len(list(folder.glob('*.png'))), 1)

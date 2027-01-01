"""Regression checks for exact cache keys and per-frame menu matching."""
from threading import Event
from unittest import TestCase, SkipTest
from unittest.mock import Mock, call, patch

import numpy as np
from PIL import Image

from autotrader import menu, vision
from autotrader.component_price import current_price
from autotrader.play import Live, free_recipe


def frame(tag):
    try:
        path = vision.sample(tag)
    except StopIteration:
        raise SkipTest("Local HUD samples not available")
    with Image.open(path) as image:
        return vision.pixels(image)


class PriceTests(TestCase):
    def test_scroll_window_keeps_both_edges_and_rejects_bad_offsets(self):
        # A full-height mock digit means only one exact window can pass,
        # including the very last window of the search.
        reader = Mock()
        reader.number.side_effect = lambda row: 0 if row.all(axis=0).sum() == 31 else None
        for top in (0, 148, 492):
            for dx in (7, 8, 18, 19):
                with self.subTest(top=top, dx=dx):
                    crop = np.zeros((520, 114, 3), dtype=np.uint8)
                    x, y = 48 + dx, top + 4
                    crop[y-4:y+21, x-52:x-9] = (143, 96, 42)
                    crop[y:y+16, x:x+9] = (220, 175, 10)
                    crop[y:y+16, x+15:x+37] = (220, 175, 10)
                    expected = (354 + dx - 35, 330 + top + 8) if 8 <= dx <= 18 else None
                    self.assertEqual(free_recipe(crop, 354, reader, origin=(306,326)), expected)

    def test_blank_and_truncated_scroll_strips_skip_ocr(self):
        reader = Mock()
        for height, width in ((520,114), (21,114), (520,51)):
            crop = np.zeros((height, width, 3), dtype=np.uint8)
            self.assertIsNone(free_recipe(crop, 354, reader, origin=(306,326)))
        reader.number.assert_not_called()

    def test_price_changed_blank_restored_and_balance_mode(self):
        a = frame("160400")
        reader = vision.Reader()
        mask = vision.price_area(a,354,0)
        vision._read_number.cache_clear()
        self.assertEqual(reader.number(mask),2500)
        self.assertEqual(reader.number(mask.copy()),2500)
        self.assertEqual(vision._read_number.cache_info().hits,1)
        self.assertIsNone(reader.number(mask,balance=True))
        self.assertIsNone(reader.number(mask.reshape(8,-1)))
        mask[:] = vision.price_area(a,656,0)
        self.assertEqual(reader.number(mask),2050)
        mask[:] = False
        self.assertIsNone(reader.number(mask))
        mask[:] = vision.price_area(a,354,0)
        self.assertEqual(reader.number(mask),2500)

    def test_cache_is_bounded_and_unknown_masks_stay_unknown(self):
        reader = vision.Reader()
        vision._read_number.cache_clear()
        limit = vision._read_number.cache_info().maxsize
        for i in range(limit+30):
            mask = np.zeros((16,106), dtype=bool)
            mask.flat[i] = True
            self.assertIsNone(reader.number(mask))
        self.assertEqual(vision._read_number.cache_info().currsize, limit)

    def test_component_price_tracks_pixels_not_column_or_item(self):
        a = frame("160400")
        header = a[291:337,231:477].copy()
        self.assertEqual(current_price(header),1250)
        header[:] = a[291:337,533:779]
        self.assertEqual(current_price(header),900)
        header[:] = 0
        self.assertIsNone(current_price(header))

    def test_parchment_cache_cannot_change_an_older_frame(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0,256,(36,100,3),dtype=np.uint8)
        tile = image[:,::2]
        original = vision.recipe_signature(tile)
        self.assertIs(vision.recipe_signature(tile.copy()),original)
        self.assertFalse(original.flags.writeable)
        tile[:] = 0
        self.assertFalse(vision.recipe_signature(tile).any())
        self.assertTrue(original.any())

    def test_filtered_owned_matches_equal_full_template_scan(self):
        rng = np.random.default_rng(71)
        label = vision.HUD_TEMPLATES["owned"]
        for width in (80,264):
            mask = np.zeros((98,width),dtype=bool)
            for y,missing in [(0,84),(21,85),(45,0),(80,35)]:
                pattern = label.copy()
                pattern.flat[rng.choice(np.flatnonzero(label), missing, replace=False)] = False
                mask[y:y+11,-72:] = pattern
            for value in (mask, ~mask, rng.random(mask.shape) < .2):
                windows = np.lib.stride_tricks.sliding_window_view(value,label.shape)
                rows = np.flatnonzero(((windows != label).sum((2,3)) < 85).any(1))
                expected = 1 + (np.diff(rows)>12).sum() if rows.size else 0
                self.assertEqual(vision._owned_matches(value.shape,np.packbits(value).tobytes()),expected)


class MenuTests(TestCase):
    def test_packed_votes_match_independent_pixel_counts(self):
        rng = np.random.default_rng(99)
        for name in ("header","sell","lock","unlock"):
            label,ink,_ = menu._template(name)
            h,w = label.shape
            for height,width in ((1,1),(3,7),(10,13),(46,188)):
                zone = rng.integers(0,766,(height+h-1,width+w-1),dtype=np.uint16)
                zone[0,:] = 345
                zone[-1,:] = 346
                windows = np.lib.stride_tricks.sliding_window_view(zone,label.shape)
                reference = sum((windows[:,:,y,x] > 345).astype("i2") for y,x in ink)
                np.testing.assert_array_equal(menu._votes(zone,(height,width),ink),reference)

    def test_reuse_only_confirmed_header_on_same_frame(self):
        image = frame("lock 2")
        with patch.object(menu,"_find_anchor",wraps=menu._find_anchor) as find:
            active = menu.MenuFrame(image,2)
            self.assertEqual(active.target("lock"),(1325,946))
            self.assertEqual(active.target("sell"),(1291,986))
            find.assert_called_once()
            blank = menu.MenuFrame(np.zeros_like(image),2)
            self.assertIsNone(blank.target("sell"))
            self.assertEqual(find.call_count,2)

    def test_maximum_speed_captures_only_menu_and_preserves_absolute_targets(self):
        image = Image.fromarray(frame("lock 2"))
        box = menu.menu_box(2)
        live = Live(None, Event(), Mock(), None)
        live.click, live.move_to, live.wait = Mock(), Mock(), Mock()
        with patch("autotrader.play.capture",return_value=image.crop(box)) as grab:
            self.assertEqual(live.locate_menu(2,"lock"),(1325,946))
        self.assertEqual(grab.call_args_list,[call(box),call(box)])
        self.assertEqual(live.sell_targets,{2:(1291,986)})
        live.move_to.assert_called_once_with((1325,946))
        live.click.assert_called_once_with((1215,962),right=True)

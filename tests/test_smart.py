"""Smart F7 tests. No native mouse input, even if a test fails."""
from collections import Counter
from dataclasses import replace
from itertools import combinations
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, call, patch

import numpy as np
from PIL import Image

from autotrader.catalog import key, recipes
from autotrader.inventory import STASH, purchase_slots
from autotrader.play import Live, Stop, candidate, changed_slots
from autotrader.shop import Offer, SHARD
from autotrader.smart import Repeat, SmartBuyer
from autotrader.smart_plan import (Column, Held, Row, VARIANTS, conflict, keep_slots,
                                    plans, read_column, assign_slots)
from autotrader.vision import CENTERS, ROOT, Reader, Reading, pixels, sample


def entry(i, name, *, owned=(), variant=0, price=1000):
    rec = recipes(name)[variant]
    parts = tuple(map(key,rec['parts']))
    rows = tuple(Row(n,316+73*j,j in owned) for j,n in enumerate(parts))
    return (Column(i,parts,rows), Offer(name,price,len(parts),has_recipe=rec['has_recipe'],
                                       owned_count=len(owned),owned=bool(owned)))


def options(entries, stock=None, *, pending=None, follow=None, protected=()):
    cols, offers = zip(*entries)
    return plans(Reading(offers,99999,(0,0)),cols,protected,stock or {},
                 set(range(4)) if pending is None else pending,follow)


def part(name, locked=False):
    return Held(frozenset((key(name),)),locked)


class Graph(TestCase):
    def test_shared_seed_wins_regardless_of_shop_row(self):
        items = [entry(0,"Crystalys"),entry(1,"Phase Boots"),entry(2,"Falcon Blade"),entry(3,"Vanguard")]
        plan = options(items)[0]
        self.assertIn(plan.column.index, (0,1,2))
        self.assertEqual([s.name for s in plan.seeds], ['blades of attack'])

    def test_popular_component_and_nonfirst_row(self):
        p = options([entry(0,"Perseverance"),entry(1,"Black King Bar")])[0]
        self.assertEqual(p.column.index,1)
        self.assertEqual(p.seeds[0].name,'ogre axe')
        self.assertEqual(options([entry(0,"Crystalys")])[0].seeds[0].y,389)

    def test_follow_then_originals_and_reuse(self):
        items = [entry(0,"Sange"),entry(1,"Phase Boots",owned=(2,))]
        stock = {2:part('Blades of Attack', True), 5:part('Void Stone'), 7:Held(scroll='crystalys')}
        plan = options(items,stock,pending={0},follow=1)[0]
        self.assertEqual((plan.column.index,plan.seeds,plan.locks), (1,(),()))
        self.assertEqual(len(plan.slots), 3)
        self.assertEqual(options(items,stock,pending={0})[0].column.index,0)
        self.assertEqual(keep_slots(stock,[c for c,o in items]), {2})

    def test_mask_of_madness_requires_its_own_free_scroll(self):
        mask, staff = Counter(['morbid mask']), Counter(['quarterstaff'])
        self.assertIsNone(conflict(mask,staff,set()))
        self.assertIsNone(conflict(mask,staff,{'keen optic'}))
        self.assertEqual(conflict(mask,staff,{'mask of madness'})[0],'mask of madness')
        stock = {4:part('Morbid Mask'),5:part('Quarterstaff')}
        plan = options([entry(0,'Keen Optic')], stock)[0]
        self.assertFalse(plan.locks)
        self.assertEqual([s.name for s in plan.seeds],["sage's mask"])

    def test_cross_column_lock_only_with_matching_recipe(self):
        stock = {12:part('Ring of Health')}
        opts = options([entry(0,'Echo Sabre')], stock)
        self.assertTrue(opts)
        self.assertTrue(all(not p.locks for p in opts))
        stock[7] = Held(scroll='perseverance')
        opts = options([entry(0,'Echo Sabre')], stock)
        self.assertTrue(opts)
        self.assertTrue(all(p.locks == (12,) for p in opts))
        stock[12] = part('Ring of Health', True)
        self.assertFalse(options([entry(0,'Echo Sabre')],stock)[0].locks)

    def test_own_recipe_does_not_reserve_a_second_scroll(self):
        c,o = entry(0,'Crystalys',owned=(1,))
        result = options([(c,replace(o,recipe_owned=True))],protected={1,7})[0]
        self.assertEqual(result.slots, (2,))
        self.assertFalse(result.seeds)
        self.assertEqual(result.locks, ())

    def test_scroll_and_multiple_copies(self):
        self.assertIsNone(conflict(Counter(), Counter(['mithril hammer']), set()))
        self.assertIsNone(conflict(Counter(['mithril hammer']), Counter(['orb of blight']), set()))
        hammers = Counter(['mithril hammer','mithril hammer'])
        orb = Counter(['orb of blight'])
        self.assertIsNone(conflict(hammers,orb,set()))
        self.assertIsNone(conflict(Counter(['mithril hammer']),orb,{'desolator'}))
        self.assertEqual(conflict(hammers,orb,{'desolator'})[0],'desolator')
        self.assertIsNone(conflict(Counter(['claymore']), Counter(['blades of attack']),set()))
        self.assertEqual(conflict(Counter(['claymore']),Counter(['blades of attack']),{'crystalys'})[0],'crystalys')
        self.assertEqual(options([entry(0,'Falcon Blade')], {1:part('Claymore'),7:Held(scroll='crystalys')})[0].locks,(1,))

    def test_trident_does_not_enable_all_intermediate_pairs(self):
        self.assertTrue(recipes('Trident')[0]['has_recipe'])
        p = options([entry(0,'Trident')])[0]
        self.assertEqual(len(p.seeds),1)
        for pair in combinations(p.column.parts,2):
            self.assertIsNone(conflict(Counter(),Counter(pair),{'trident'}))
        c,o = entry(0,'Trident')
        self.assertTrue(options([(replace(c,rows=c.rows[:1]),o)]))
        stock = {7:Held(scroll='kaya and sange'),8:Held(scroll='sange and yasha'),
                 9:Held(scroll='yasha and kaya')}
        self.assertEqual(len(options([(c,o)],stock)[0].seeds),2)

    def test_every_catalogue_variant_after_locks(self):
        seen = 0
        for name, variants in VARIANTS.items():
            for j, _ in enumerate(variants):
                c,o = entry(0,name,variant=j)
                p = options([(c,o)])[0]
                free = c.missing - Counter(r.name for r in p.seeds)
                self.assertTrue(p.seeds, name)
                self.assertIsNone(conflict(Counter(),c.missing,set()),name)
                self.assertIsNotNone(conflict(Counter(),c.missing,{name}),name)
                self.assertIsNone(conflict(Counter(),free,{name}), name)
                seen += 1
        self.assertGreaterEqual(seen,159)

    def test_unresolved_slots_cannot_escape_locking(self):
        stock = {1:Held(frozenset(('ring of health','claymore'))),
                 6:Held(frozenset(('ring of health','claymore')))}
        self.assertFalse(options([entry(0,'Echo Sabre')],stock)[0].locks)
        with_recipe = {**stock,7:Held(scroll='perseverance')}
        self.assertEqual(set(options([entry(0,'Echo Sabre')],with_recipe)[0].locks),{1,6})
        actual = assign_slots(np.zeros((1080,1920,3),'uint8'),0,(1,6),Counter(('ring of health','claymore')))
        self.assertEqual(stock,actual)

    def test_identical_components_need_no_pixel_data(self):
        self.assertEqual(assign_slots(None,0,(2,5),Counter({'belt of strength':2})),
                         {2:part('Belt of Strength'),5:part('Belt of Strength')})

    def test_pins_and_affordability(self):
        col,offer = entry(0,"Vanguard")
        for change in [dict(pinned=True),dict(pinned=None),dict(price=99999),dict(enabled=False)]:
            self.assertFalse(options([(col,replace(offer,**change))]))

    def test_real_four_column_images(self):
        try:
            shot = sample('162133')
        except StopIteration:
            self.skipTest("No local screenshots")
        reader = Reader()
        with Image.open(shot) as im:
            a = pixels(im)
            offers = reader.read(im).offers
        cols = [read_column(a,i,o) for i,o in enumerate(offers)]
        self.assertTrue(all(cols))
        self.assertIn('belt of strength',cols[3].parts)
        self.assertEqual(cols[1].owned, ('mithril hammer',))
        self.assertEqual(Counter(cols[2].owned),Counter(['mithril hammer','orb of blight']))
        self.assertEqual(len(cols[0].parts),4)
        self.assertEqual(len(cols[0].rows),3)


class Session(TestCase):
    def setUp(self):
        self.live = SmartBuyer(None,Event(),Mock(),.125)
        self.live.baseline_slots = frozenset({2})
        self.live.stock = {}
        for method in ('click','menu','verify_new','check_main_icon','inventory_delta','frame','wait'):
            setattr(self.live,method,Mock())
        self.live.inventory_delta.return_value = set()

    def pelt(self, *, spent=1700, scroll=True, wrong_icon=False, price=0):
        # Replay the full-stash layout. Frame pixels and the mouse are local fixtures.
        buyer = self.live
        buyer.baseline_slots = frozenset({1,2,3,6})
        buyer.stock = {s:part('Ogre Axe',True) for s in (4,5,7,8,9,10,11)}
        col, item = entry(1,'Pelt of the Old Wolf',price=1700)
        before = Reading((item,)*4,10745,(0,0))
        current = replace(item,owned=True,owned_count=3,price=price)
        now = Reading((item,current,item,item),10745-spent,(0,0))
        plan = plans(before,[col],buyer.baseline_slots,buyer.stock,{1},None)[0]
        self.assertEqual(plan.slots,(12,13,14,15))
        image = Image.new('RGB',(1920,1080))
        buyer.baseline = pixels(image)
        paper = Image.new('RGB',(50,36),(115,60,15))
        paper.paste((244,180,75),(4,9,28,22))
        image.paste(paper,(609,510))
        strip = image.crop((608,326,722,846))
        if scroll:
            tile = paper.resize((38,28))
            if wrong_icon:
                tile = tile.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            image.paste(tile,(1862,908))
        buyer.frame.return_value = pixels(image),now
        actual = set(buyer.stock) | set(plan.slots)
        if not scroll:
            actual.remove(15)
        with (patch('autotrader.smart.new_slots',return_value=actual),
              patch('autotrader.smart.changed_slots',side_effect=lambda *args, slots, **kw: {12,13,14,15} & slots),
              patch('autotrader.smart.monotonic',side_effect=[0,3.1]),
              patch('autotrader.play.free_recipe',return_value=(634,528)),
              patch('autotrader.play.capture',return_value=strip)):
            return buyer.buy(buyer.baseline,before,plan)

    def test_same_pelt_after_purchase_updates_all_slots_without_reclick(self):
        _,now = self.pelt()
        self.assertEqual(now.gold,9045)
        self.assertEqual(self.live.stock[15],Held(scroll='pelt of the old wolf'))
        self.assertEqual(set(self.live.stock),set(range(1,16))-{1,2,3,6})
        self.live.report.assert_called_with('purchased',frozenset(self.live.stock))
        self.assertEqual(self.live.click.call_args_list.count(call((634,528))),1)
        self.live.frame.assert_called_once()

    def test_same_item_can_also_roll_again_with_positive_price(self):
        self.pelt(price=1500)
        self.assertIn(15,self.live.stock)

    def test_same_item_missing_scroll_cannot_use_optional_shortcut(self):
        with self.assertRaisesRegex(Stop,"Жду свиток в ячейке 15"):
            self.pelt(scroll=False)
        self.assertNotIn(15,self.live.stock)
        self.assertEqual(self.live.click.call_args_list.count(call((634,528))),1)

    def test_zero_total_does_not_compare_a_delivered_free_scroll(self):
        with patch('autotrader.smart.received_scroll', side_effect=AssertionError('icon lookup')):
            self.pelt(wrong_icon=True)
        self.assertEqual(self.live.stock[15].scroll, 'pelt of the old wolf')
        self.live.frame.assert_called_once()

    def test_wrong_scroll_does_not_confirm_same_item_with_positive_price(self):
        with self.assertRaisesRegex(Stop,"подтверждение свитка"):
            self.pelt(wrong_icon=True,price=1500)
        self.assertNotIn(15,self.live.stock)

    def test_same_offer_requires_exact_payment(self):
        with self.assertRaisesRegex(Stop,"вместо 1700 списано 1699"):
            self.pelt(spent=1699)
        self.assertNotIn(15,self.live.stock)

    def test_mark_only_after_three_separate_confirmed_sales(self):
        buyer = self.live
        c,o = entry(1,'Necronomicon',price=1700)
        zero = replace(o,price=0,owned=True,owned_count=2)
        start = Reading((o,)*4,10745,(0,0))
        after = replace(start,offers=(o,zero,o,o),gold=9045)
        buyer.frame.return_value = None,start
        masks = []
        def columns(a,reading,allowed):
            masks.append(tuple(allowed))
            return [c] if allowed[1] else []
        buyer.columns = columns
        def buy(a,reading,plan):
            self.assertNotIn(call('marked',key(o.name)),buyer.report.call_args_list)
            buyer.stock = {1:part('Staff of Wizardry',True),2:part('Belt of Strength'),
                           7:Held(scroll=key(o.name))}
            self.assertEqual(set(plan.slots),set(buyer.stock))
            return None,after
        buyer.buy = Mock(side_effect=buy)
        buyer.inventory_frame = Mock(return_value=None)
        buyer.next_frame = Mock(side_effect=[(None,start,set())]*3)
        with (patch('autotrader.smart.inventory_offset',return_value=0),
              patch('autotrader.smart.new_slots',return_value=set()),
              patch('autotrader.smart.personal_slots',return_value=frozenset())):
            buyer.run_smart([False,True,False,False],0)
        self.assertEqual([m[1] for m in masks],[True,False]*3+[False])
        self.assertEqual(buyer.buy.call_count,3)
        self.assertEqual(buyer.menu.call_args_list,[call(i,'sell') for i in (1,2,7)]*3)
        self.assertEqual(buyer.report.call_args_list.count(call('marked',key(o.name))),1)
        buyer.frame.assert_called_once()

    def test_lock_before_buy_and_reuse_after_two_rolls(self):
        buyer = self.live
        rows = [entry(0,"Crystalys"),entry(0,"Sange"),entry(0,"Falcon Blade",owned=(0,))]
        frames = [np.full((1080,1920,3),i*40,'uint8') for i in range(4)]
        reads = [Reading((o,)*4,10000-i*1000,(0,0)) for i,(c,o) in enumerate(rows+[entry(0,"Vanguard")])]
        buyer.baseline = frames[0]
        buyer.frame.side_effect = list(zip(frames[1:],reads[1:]))
        delta = set()
        with (patch('autotrader.smart.changed_slots',return_value=set()),
              patch('autotrader.smart.new_slots',side_effect=lambda *args: delta.copy())):
            for i, row in enumerate(rows):
                p = options([row], buyer.stock, protected={2})[0]
                delta.update(p.slots)
                buyer.buy(frames[i],reads[i],p)
        self.assertEqual(buyer.click.call_args_list[0],call((CENTERS[0],389)))
        self.assertEqual(buyer.menu.call_args_list,[call(1,'lock'),call(1,'unlock'),
                                                   call(4,'lock'),call(4,'unlock')])
        self.assertEqual(buyer.frame.call_count,3)
        self.assertEqual(buyer.verify_new.call_count,2)
        self.assertEqual(len(buyer.stock),9)
        self.assertNotIn(2,buyer.stock)
        self.assertTrue(buyer.stock[1].locked)

    def test_partial_sale_preserves_useful_parts_and_personal_slots(self):
        buyer = self.live
        buyer.stock = {1:part("Blades of Attack"),3:part("Mithril Hammer"),8:Held(scroll='crystalys'),
                       11:part("Ogre Axe")}
        c,o = entry(0,"Phase Boots",owned=(2,))
        now = Reading((o,)*4,1000,(0,0))
        buyer.next_frame = Mock(return_value=(None,replace(now,gold=4200),{1}))
        locked = object()
        buyer.inventory_frame = Mock(return_value=locked)
        with patch('autotrader.smart.new_slots',return_value=set()) as check:
            buyer.release(None,now,[c])
        self.assertEqual(buyer.menu.call_args_list,[call(1,"lock"),call(1,"unlock"),
                                                   call(11,"sell"),call(3,"sell"),call(8,"sell")])
        self.assertEqual(buyer.stock,{1:part("Blades of Attack",True)})
        buyer.inventory_frame.assert_called_once_with(None)
        check.assert_called_once_with(None,locked,{1,2,3,8,11},confirmed_locks={1},known_scrolls={8})
        buyer.next_frame.assert_called_once_with(locked,{1},{1},selling=[11,3,8])

    def test_zero_offer_moves_and_previous_column_refreshes_before_sale(self):
        buyer = self.live
        c,pelt = entry(1,"Pelt of the Old Wolf",price=1700)
        done = replace(pelt,owned=True,owned_count=3,price=0)
        empty = Offer('',-1,0)
        lance = entry(0,'Dragon Lance')[1]
        pipe = entry(1,'Pipe of Insight')[1]
        start = Reading((lance,pelt,empty,empty),13808,(0,0))
        moved = replace(start,offers=(done,empty,empty,empty),gold=10433)
        settled = replace(moved,offers=(done,pipe,empty,empty))
        buyer.frame.return_value = None,start
        def buy(a,reading,plan):
            if plan.column.index == 1:
                buyer.stock[13] = Held(scroll=key(pelt.name))
                return None,replace(start,offers=(lance,done,empty,empty),gold=12108)
            return None,moved
        buyer.buy = Mock(side_effect=buy)
        buyer.next_frame = Mock(return_value=(None,settled,{13}))
        def visible(a,reading,allowed):
            if reading == start:
                return [c]
            if reading.offers[0] == lance:
                return [entry(0,'Dragon Lance')[0]]
            return []
        buyer.columns = Mock(side_effect=visible)
        buyer.release = Mock(return_value=None)
        with (patch('autotrader.smart.inventory_offset',return_value=0),
              patch('autotrader.smart.personal_slots',return_value=frozenset())):
            buyer.run_smart([True,True,False,False],0)
        self.assertEqual(buyer.buy.call_count,2)
        buyer.next_frame.assert_called_once()
        credited = replace(settled,offers=(replace(done,recipe_owned=True),pipe,empty,empty))
        buyer.release.assert_called_once_with(None,credited,[],[pipe.name])
        self.assertEqual(buyer.columns.call_args.args[2],[False,True,False,False])

    def test_zero_price_without_purchased_scroll_stays_available(self):
        c,o = entry(0,'Pelt of the Old Wolf',owned=(0,1,2),price=0)
        state = Reading((o,)*4,5000,(0,0))
        self.assertTrue(plans(self.live.known_recipes(state),[c],{1,2,3},{},{0},None))

    def test_known_recipe_follows_name_without_icons_until_sold(self):
        c,o = entry(0,'Crystalys',owned=(0,))
        state = Reading((o,entry(1,'Vanguard')[1],o,o),5000,(0,0))
        self.live.stock[8] = Held(scroll='crystalys')
        known = self.live.known_recipes(state)
        self.assertEqual([offer.recipe_owned for offer in known.offers],[True,False,True,True])
        self.assertEqual(plans(known,[c],{1},self.live.stock,{0},None)[0].slots,(2,))
        self.live.stock.clear()
        self.assertFalse(self.live.known_recipes(state).offers[0].recipe_owned)

    def test_only_a_sale_from_this_purchase_counts_once(self):
        offer = entry(0,"Giant's Ring")[1]
        reading = Reading((offer,)*4,10745,(0,0))
        repeat = Repeat(key(offer.name), slots=frozenset({5,8}))
        repeats, marked = {0:repeat}, set()
        repeat.after_sale({5,8})  # An unrelated sale.
        self.live.check_repeats(reading,repeats,marked)
        self.assertEqual(repeat.count,0)
        repeat.after_sale({5})  # The scroll sold, one component stayed.
        self.live.check_repeats(reading,repeats,marked)
        self.assertEqual(repeat.count,1)
        repeat.after_sale(set())  # The same purchase's remaining component.
        self.live.check_repeats(reading,repeats,marked)
        self.assertEqual(repeat.count,1)
        self.assertFalse(marked)

    def test_unreadable_frame_waits_and_different_item_breaks_streak(self):
        offer = entry(0,'Phase Boots')[1]
        repeat = Repeat(key(offer.name),count=2,slots=frozenset({4}))
        repeats, marked = {0:repeat}, set()
        repeat.after_sale(set())
        unknown = Reading((Offer('',-1,0),offer,offer,offer),10000,(0,0))
        self.live.check_repeats(unknown,repeats,marked)
        self.assertEqual(repeat.count,2)
        changed = replace(unknown,offers=(entry(0,'Sange')[1],offer,offer,offer))
        self.live.check_repeats(changed,repeats,marked)
        self.live.check_repeats(replace(unknown,offers=(offer,)*4),repeats,marked)
        self.assertEqual(repeats,{})
        self.assertFalse(marked)

    def test_mark_follows_item_and_does_not_block_the_other_columns(self):
        buyer = self.live
        c,o = entry(0,'Pelt of the Old Wolf',price=1700)
        other,boots = entry(1,'Phase Boots')
        start = Reading((o,boots,boots,boots),18300,(0,0))
        same = replace(start,offers=(replace(o,price=0),boots,boots,boots),gold=16600)
        moved = replace(start,offers=(boots,boots,o,boots),gold=15600)
        buyer.frame.return_value = None,start
        masks = []
        def visible(a,reading,allowed):
            masks.append(tuple(allowed))
            if len(masks) <= 6 and allowed[0]:
                return [c]
            if len(masks) == 7:
                return [other]
            return []
        buyer.columns = visible
        def buy(a,reading,plan):
            if plan.column.index == 1:
                return None,moved
            buyer.stock[plan.slots[-1]] = Held(scroll=key(o.name))
            return None,same
        def release(a,reading,cols,unresolved):
            if not buyer.stock:
                return None
            buyer.stock.clear()
            return None,start
        buyer.buy = Mock(side_effect=buy)
        buyer.release = Mock(side_effect=release)
        with (patch('autotrader.smart.inventory_offset',return_value=0),
              patch('autotrader.smart.personal_slots',return_value=frozenset())):
            buyer.run_smart([True]*4,0)
        self.assertEqual(masks[-2:],[(False,True,True,True),(True,True,False,True)])
        self.assertEqual([c.args[2].column.index for c in buyer.buy.call_args_list],[0,0,0,1])
        self.assertNotIn(o.name,buyer.release.call_args.args[3])

    def test_fills_past_four_then_releases_and_continues(self):
        buyer = self.live
        c,o = entry(0,'Crystalys')
        now = Reading((o,)*4,50000,(0,0))
        buyer.frame.return_value = None,now
        buyer.columns = Mock(return_value=[replace(c,index=i) for i in range(4)])
        trace = []
        def buy(a,reading,p):
            trace.append(p.column.index)
            for slot in p.slots:
                self.assertNotIn(slot,buyer.stock)
                buyer.stock[slot] = part('Claymore',True)
            if len(trace) > 6:
                buyer.cancelled.set()
            return a, reading
        def release(a,reading,cols,unresolved):
            trace.append(len(buyer.stock))
            buyer.stock.clear()
            return a,reading
        buyer.buy = buy
        buyer.release = release
        with (patch('autotrader.smart.inventory_offset',return_value=0),
              patch('autotrader.smart.personal_slots',return_value=frozenset())):
            buyer.run_smart([True]*4,0)
        self.assertEqual(trace[:6],[0,1,2,3,0,15])
        self.assertEqual(len(trace),7)
        self.assertEqual(buyer.frame.call_count,1)

    def test_unconfirmed_lock_prevents_bulk_click(self):
        buyer = self.live
        c,o = entry(0,"Crystalys")
        buyer.menu.side_effect = [None,Stop("no lock")]
        with self.assertRaises(Stop):
            buyer.buy(None,Reading((o,)*4,10000,(0,0)),options([(c,o)],protected={2})[0])
        self.assertEqual(buyer.click.call_count,1)
        self.assertFalse(buyer.stock[1].locked)


class LockOverlayTests(TestCase):
    def setUp(self):
        from tests.test_v110 import board
        self.board = board
        self.gear = frozenset({1,2,3})
        self.full = board(range(1,16))
        self.locked = self.full.copy()
        for slot in (11,12):
            x = STASH[slot]
            self.locked[918:926,x:x+14] = 245
            self.locked[912:919,x+3:x+10] = 190
        self.buyer = SmartBuyer(None,Event(),Mock(),.125)
        self.buyer.menu = Mock()
        self.buyer.wait = Mock()
        self.buyer.baseline_slots = self.gear
        self.buyer.baseline = board(self.gear)
        self.buyer.stock = {i:part('Claymore') for i in range(4,16)}
        self.buyer.stock[11] = part('Ring of Protection')
        self.buyer.stock[12] = part('Talisman of Evasion')
        self.col, offer = entry(0,'Pelt of the Old Wolf')
        self.before = Reading((offer,)*4,10433,(0,0))

    def run_release(self):
        with patch('autotrader.play.capture',side_effect=lambda box: Image.fromarray(self.locked).crop(box)) as grab:
            self.buyer.release(self.full,self.before,[self.col])
        grab.assert_called_once()

    def test_only_newly_confirmed_lock_changes_accepted(self):
        self.assertEqual(changed_slots(self.full,self.locked),{11,12})
        self.assertEqual(changed_slots(self.full,self.locked,confirmed_locks={11}),{12})
        self.assertEqual(changed_slots(self.full,self.locked,confirmed_locks={11,12}),set())
        self.assertEqual(changed_slots(self.locked,self.full,confirmed_locks={11,12}),{11,12})

    def test_full_inventory_after_locks_sells_only_excess(self):
        result = self.board(self.gear | {11,12})
        result[908:932,1698:1772] = self.locked[908:932,1698:1772]
        self.buyer.frame = Mock(return_value=(result,replace(self.before,gold=17000)))
        self.run_release()
        order = [c.args[0] for c in self.buyer.menu.call_args_list if c.args[1]=='sell']
        self.assertEqual(order,[15,14,13,10,4,5,6,7,8,9])
        self.assertEqual(set(self.buyer.stock),{11,12})
        self.buyer.frame.assert_called_once()

    def test_changed_item_under_lock_blocks_queue(self):
        self.locked[908:932,1698:1714] = (0,220,130)
        with self.assertRaises(Stop):
            self.run_release()
        self.assertNotIn('sell',[c.args[1] for c in self.buyer.menu.call_args_list])

    def dragon_lance_sale(self, *, transient=False, persistent=False):
        from autotrader.inventory import slot_point
        buyer = self.buyer
        full = self.board(range(1,15))
        locked = full.copy()
        keep = {5,8,9}
        result = self.board(self.gear | keep)
        buyer.stock.pop(15)
        buyer.stock[5] = part('Belt of Strength')
        buyer.stock[8] = buyer.stock[9] = Held(frozenset(('buckler','ring of basilius')))
        cols,offers = zip(entry(0,'Dragon Lance',owned=(1,),price=2050),
                          entry(1,'Assault Cuirass',owned=(0,),price=5375),
                          entry(2,'Havoc Hammer',price=5300),entry(3,'Vanguard',price=1950))
        before = Reading(offers,12136,(0,0))
        after = replace(before,gold=16127)
        for slot in keep:
            x,y = slot_point(slot)
            for a in (locked,result):
                a[y-7:y+4,x:x+14] = 245
                a[y-12:y-7,x+3:x+10] = 190
        # The backpack dims a previously verified padlock. The old reference
        # treated this as a replacement even though the item did not move.
        x,y = slot_point(8)
        result[y-7:y,x:x+14] = 165
        self.assertEqual(changed_slots(full,result,confirmed_locks=keep) & keep,{8})
        self.assertFalse(changed_slots(locked,result) & keep)
        bad = result.copy()
        bad[y-12:y+12,x-22:x] = (0,220,130)
        buyer.frame = Mock(return_value=(bad if persistent else result,after))
        if transient:
            buyer.frame.side_effect = [(bad,after),(result,after)]
        buyer.wait = Mock()
        with patch('autotrader.play.capture',side_effect=lambda box: Image.fromarray(locked).crop(box)) as grab:
            _, now = buyer.release(full,before,cols)
        grab.assert_called_once()
        self.assertEqual(now.gold,16127)
        self.assertEqual(set(buyer.stock),keep)
        self.assertTrue(all(p.locked for p in buyer.stock.values()))
        self.assertTrue(plans(now,cols,self.gear,buyer.stock,set(range(4)),None))

    def test_backpack_lock_fade_after_eight_sales(self):
        self.dragon_lance_sale()
        self.buyer.frame.assert_called_once()
        self.buyer.wait.assert_not_called()
        self.assertEqual([c.args[0] for c in self.buyer.menu.call_args_list if c.args[1]=='sell'],
                         [14,13,12,11,10,4,6,7])

    def test_transient_retained_icon_only_retries_frame(self):
        self.dragon_lance_sale(transient=True)
        self.assertEqual(self.buyer.frame.call_count,2)
        self.assertEqual(sum(c.args[1]=='sell' for c in self.buyer.menu.call_args_list),8)

    def test_persistent_retained_icon_change_stops_and_names_slot(self):
        with patch('autotrader.smart.monotonic',side_effect=[0,0,3.1]):
            with self.assertRaisesRegex(Stop,r'сохранённых компонентов в ячейках \[8\]'):
                self.dragon_lance_sale(persistent=True)
        self.assertEqual(sum(c.args[1]=='sell' for c in self.buyer.menu.call_args_list),8)

    def crystalys_sale(self, *, locked=True, changed=False, delayed=False):
        # A previous offer is replaced by Crystalys. A confirmed Blades of
        # Attack in slot 6 can only be reused if the shop now recognises it.
        buyer = self.buyer
        buyer.stock = {4:part("Ogre Axe"),6:part("Blades of Attack",locked)}
        initial = self.board(self.gear | {4,6})
        after = self.board(self.gear | {6})
        if changed:
            after[998:1022,1258:1302] = (0,220,130)
        old,offer = entry(0,"Vanguard")
        fresh,new = entry(0,"Crystalys",owned=(1,),price=1588)
        before = Reading((offer,)*4,13500,(0,0))
        now = Reading((new,)*4,17558,(0,0))
        buyer.frame = Mock(side_effect=[(after,now),(buyer.baseline if delayed else after,now)])
        buyer.wait = Mock()
        buyer.start_gold = now.gold
        with (patch.object(buyer,"inventory_frame",return_value=initial),
              patch("autotrader.smart.read_column",return_value=fresh),
              patch("autotrader.smart.monotonic",side_effect=[0,0,1,3.5])):
            buyer.release(initial,before,[old])

    def test_locked_part_needed_by_new_offer_is_reused_after_two_frames(self):
        self.crystalys_sale()
        self.assertEqual(self.buyer.stock,{6:part("Blades of Attack",True)})
        self.assertEqual(self.buyer.frame.call_count,2)
        self.assertEqual(self.buyer.menu.call_args_list,[call(4,"sell"),call(6,"sell")])

    def test_delayed_sale_does_not_create_phantom_stock(self):
        self.crystalys_sale(delayed=True)
        self.assertFalse(self.buyer.stock)
        self.assertEqual(self.buyer.menu.call_count,2)

    def test_unlocked_or_replaced_item_cannot_be_adopted(self):
        for params in (dict(locked=False),dict(changed=True)):
            with self.subTest(**params):
                self.setUp()
                with self.assertRaisesRegex(Stop,r"яче.*\[6\]"):
                    self.crystalys_sale(**params)
                self.assertEqual(self.buyer.menu.call_count,2)

    def test_missing_paid_scroll_blocks_sale_even_when_its_name_is_known(self):
        self.buyer.stock[9] = Held(scroll='necronomicon')
        self.locked = self.board(set(range(1,16))-{9})
        with self.assertRaisesRegex(Stop, r"Освободились защищённые ячейки \[9\]"):
            self.run_release()
        self.assertNotIn('sell', [c.args[1] for c in self.buyer.menu.call_args_list])

    def test_personal_or_sale_slot_change_blocks_queue(self):
        for slot in (1,5):
            with self.subTest(slot=slot):
                self.setUp()
                from autotrader.inventory import slot_point
                x,y = slot_point(slot)
                self.locked[y-12:y+12,x-22:x+22] = (0,220,130)
                with self.assertRaises(Stop):
                    self.run_release()
                self.assertNotIn('sell',[c.args[1] for c in self.buyer.menu.call_args_list])


class ShardTests(TestCase):
    def setUp(self):
        self.shard = Offer(SHARD,1400,1)
        self.reading = Reading((self.shard,)*4,5000,(0,0))
        self.full = frozenset(range(1,10))
        self.live = Live(None,Event(),Mock(),.125)
        self.live.baseline_slots = self.full
        self.live.click = Mock()
        self.live.menu = Mock()
        self.live.frame = Mock()

    def test_all_occupancies(self):
        for mask in range(1<<15):
            slots = {i+1 for i in range(15) if mask & (1<<i)}
            if self.full <= slots and len(slots)<15:
                self.assertEqual(purchase_slots(self.shard,slots), (min(set(range(10,16))-slots),))
            else:
                with self.assertRaises(ValueError):
                    purchase_slots(self.shard,slots)
        for slots, ok in [(self.full,True), (self.full-{5}|{10},False), (set(range(1,16)),False)]:
            self.assertEqual(candidate(self.reading,[True]*4,slots) is not None,ok)
            self.assertEqual(bool(options([(Column(0,(),()),self.shard)], protected=slots)),ok)
        self.assertFalse(options([(Column(0,(),()),replace(self.shard,pinned=True))],protected=self.full))
        self.assertTrue(options([(Column(0,(),()),self.shard)],{9:part('Claymore')},protected=self.full-{9}))

    def test_stale_full_inventory_rejected_before_click(self):
        self.live.frame.return_value = (None,self.reading)
        with patch('autotrader.play.personal_slots',side_effect=[self.full,self.full-{9}]):
            with self.assertRaises(Stop):
                self.live.trade_shard(None,self.reading,0,self.full)
        self.live.click.assert_not_called()
        self.live.menu.assert_not_called()

    def test_sell_only_confirmed_stash_slot(self):
        after = replace(self.reading,offers=(Offer("Sange",2000,2),)*4,gold=3600)
        self.live.frame.side_effect = [(None,self.reading),(None,after),(None,replace(after,gold=5000))]
        with (patch('autotrader.play.personal_slots', return_value=self.full),
              patch('autotrader.play.shard_price',return_value=1400),
              patch('autotrader.play.changed_slots',side_effect=[set(),{10},set()]),
              patch('autotrader.play.new_slots',return_value={10}),
              patch('autotrader.play.icon',side_effect=[np.zeros(1),np.ones(1)*100])):
            self.live.single(None,self.reading,0,self.full)
        self.live.click.assert_called_once_with((CENTERS[0],316))
        self.live.menu.assert_called_once_with(10,'sell')

    def test_single_row_price_without_total(self):
        path = ROOT/'.dev/augment_log/after_crystalys.png'
        if not path.is_file():
            self.skipTest('No local Shard screenshot')
        with Image.open(path) as im:
            screen = Image.new('RGB',(1920,1080))
            screen.paste(im.crop((85,115,349,848)),(CENTERS[0]-132,115))
        first = Reader().read(screen).offers[0]
        self.assertEqual((first.name,first.price,first.parts), (SHARD,1400,1))
        self.assertFalse(first.needs_scroll_click)

    def test_real_discounted_shard_not_buyable_at_four_occupied(self):
        path = ROOT/'.dev/augment_log/f5-f6_20261230-160827-367219/0003_160855_511791.png'
        if not path.is_file():
            self.skipTest('No local F5/F6 session')
        with Image.open(path) as im:
            reading = Reader().read(im)
        self.assertEqual((reading.offers[1].name,reading.offers[1].price),(SHARD,1050))
        allowed = [False,True,False,False]
        self.assertIsNone(candidate(reading,allowed,{1,2,3,6}))
        self.assertEqual(candidate(reading,allowed,self.full),1)

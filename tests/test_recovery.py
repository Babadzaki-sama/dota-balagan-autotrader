"""Offline replays of the December 31 failures. No native input."""
from dataclasses import replace
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, call, patch

import numpy as np
from PIL import Image

from autotrader.play import (InventoryHidden, Live, NEUTRAL,
                             Stop, check_cursor, new_slots)
from autotrader.smart import SmartBuyer, verify_payment
from autotrader.smart_plan import Held, plans
from autotrader.vision import Reading
from tests.test_smart import entry, options, part
from tests.test_v110 import board


class Recovery(TestCase):
    def setUp(self):
        self.buyer = SmartBuyer(None, Event(), Mock(), .125)
        self.buyer.baseline_slots = frozenset({2})
        self.buyer.stock = {}
        for method in ('click', 'wait', 'menu', 'check_main_icon', 'verify_new', 'frame', 'move_to'):
            setattr(self.buyer, method, Mock())

    def test_paid_zero_uses_planned_slot_without_reading_recipe_or_retrying(self):
        for name, i, occupied, owned, price, gold, slots in (
            ('Necronomicon', 3, {1,2,3,4,7,8}, (0,), 1700, 9523, (5,9)),
            ("Giant's Ring", 2, {1,2,3,5}, (), 5700, 11461, (4,6,7,8)),
            ('Crystalys', 0, {1,3,7,8,9,10,12}, (0,), 1250, 8000, (2,11)),
        ):
            with self.subTest(name=name):
                buyer = self.buyer
                buyer.baseline_slots = frozenset(occupied)
                buyer.stock = ({6:part('Blade of Alacrity',True),10:part('Staff of Wizardry',True)}
                               if name == 'Necronomicon' else {})
                col, item = entry(i,name,owned=owned,price=price)
                before = Reading((item,)*4,gold,(0,0))
                plan = plans(before,[col],occupied,buyer.stock,{i},None)[0]
                self.assertEqual(plan.slots,slots)
                now = replace(before,gold=gold-price,offers=(replace(item,price=0),)*4)
                frame = np.zeros((1080,1920,3),dtype='uint8')
                actual = set(buyer.stock).union(slots)
                buyer.next_frame = Mock(return_value=(frame,now,actual))
                with (patch('autotrader.smart.received_scroll',side_effect=AssertionError('icon lookup')),
                      patch('autotrader.play.capture',side_effect=AssertionError('extra capture'))):
                    buyer.buy(frame,before,plan)
                self.assertEqual(buyer.stock[slots[-1]],Held(scroll=name.casefold()))
                self.assertEqual(set(buyer.stock),actual)
                buyer.next_frame.assert_called_once()
                buyer.wait.assert_not_called()

    def test_keen_optic_after_mask_of_madness_uses_slot_nine(self):
        buyer = self.buyer
        buyer.baseline_slots = frozenset({1,2,3})
        buyer.stock = {4:part('Morbid Mask',True),5:part('Quarterstaff'),7:Held(scroll='mask of madness')}
        col, keen = entry(2,'Keen Optic',price=515)
        offers = (entry(0,'Aether Lens',price=2288)[1],entry(1,"Fairy's Trinket",price=850)[1],
                  keen,entry(3,'Enchanted Quiver',price=2700)[1])
        before = Reading(offers,10559,(0,0))
        after = Reading((offers[0],offers[1],replace(keen,price=0,owned=True,owned_count=2),
                         offers[3]),10044,(0,0))
        plan = plans(before,[col],buyer.baseline_slots,buyer.stock,{2},None)[0]
        self.assertEqual(plan.slots,(6,8,9))
        buyer.next_frame = Mock(return_value=(None,after,set(range(4,10))))
        with (patch('autotrader.smart.received_scroll',side_effect=AssertionError('icon lookup')),
              patch('autotrader.play.capture',side_effect=AssertionError('extra capture'))):
            buyer.buy(None,before,plan)
        self.assertEqual(buyer.stock[6],part("Sage's Mask",True))
        self.assertEqual(buyer.stock[8],part('Mantle of Intelligence'))
        self.assertEqual(buyer.stock[9],Held(scroll='keen optic'))
        buyer.next_frame.assert_called_once()
        buyer.wait.assert_not_called()
        self.assertEqual(buyer.click.call_args_list,[call((958,316)),call((958,210))])

    def test_aether_lens_changed_column_before_final_debit(self):
        buyer = self.buyer
        col,item = entry(3,'Aether Lens',owned=(1,),price=1400)
        before = Reading((item,)*4,6616,(0,0))
        partial = replace(before,offers=(entry(3,'Kaya',price=888)[1],)*4,gold=5816)
        final = replace(partial,gold=5216)
        plan = plans(before,[col],buyer.baseline_slots,{}, {3}, None)[0]
        start = np.zeros((1080,1920,3),dtype='uint8')
        end = np.full_like(start,100)
        buyer.next_frame = Mock(side_effect=[(end,partial,set(plan.slots[:-1])),
                                              (end,final,set(plan.slots))])
        self.assertEqual(buyer.buy(start,before,plan)[1].gold,5216)
        buyer.click.assert_called_once_with((1260,210))
        self.assertEqual(buyer.next_frame.call_count,2)
        with (patch('autotrader.smart.monotonic',side_effect=[0,3.1]),
              self.assertRaisesRegex(Stop,'списано 800 из 1400')):
            buyer.read_when_ready(item.name,plan.slots,lambda: verify_payment(before,partial,3,False))

    def test_paid_scroll_appears_after_zero_total_and_can_be_sold(self):
        buyer = self.buyer
        buyer.baseline_slots = frozenset({1,2,3,4,7,8})
        buyer.baseline = board(buyer.baseline_slots)
        buyer.stock = {6:part('Blade of Alacrity',True),10:part('Staff of Wizardry',True)}
        initial = board(buyer.baseline_slots | buyer.stock.keys())
        col, item = entry(3,'Necronomicon',owned=(0,),price=1700)
        before = Reading((item,)*4,9523,(0,0))
        plan = plans(before,[col],buyer.baseline_slots,buyer.stock,{3},None)[0]
        now = replace(before,gold=7823,offers=(replace(item,price=0),)*4)
        delayed, full = board(set(range(1,11))-{9}), board(range(1,11))
        buyer.frame.return_value = delayed, now
        buyer.buy(initial,before,plan)
        buyer.frame.assert_called_once()
        self.assertEqual(buyer.stock[9],Held(scroll='necronomicon'))
        self.assertEqual(buyer.stock[5],part('Belt of Strength'))
        buyer.frame.return_value = full, now
        held = set(buyer.stock)
        self.assertEqual(buyer.next_frame(delayed,held,held)[2],held)
        buyer.inventory_frame = Mock(return_value=full)
        self.assertEqual(buyer.inventory_delta(delayed,set(range(1,11))),set())
        buyer.start_gold = before.gold
        buyer.frame.return_value = buyer.baseline, before
        buyer.release(delayed,now,[])
        self.assertEqual(buyer.menu.call_args_list,[call(i,'sell') for i in (10,5,6,9)])
        self.assertEqual(buyer.stock,{})
        buyer.wait.assert_not_called()

    def test_delayed_payment_and_scroll_arrival_do_not_repeat_bulk_purchase(self):
        for name, price, remaining in (
            ('Crystalys', 2000, 200), ('Crystalys', 1213, 200), ('Sange', 1000, 550),
            ('Vampire Fangs', 788, 300), ('Armlet of Mordiggian', 2506, 625),
        ):
            with self.subTest(name=name, price=price):
                buyer = self.buyer
                buyer.stock.clear()
                buyer.click.reset_mock()
                row = entry(0, name, price=price)
                plan = options([row], protected={2})[0]
                before = Reading((row[1],)*4, 8599, (0,0))
                partial = replace(before, offers=(replace(row[1], price=remaining),)*4,
                                  gold=8599-price+remaining)
                final = replace(before, offers=(entry(0,'Vanguard')[1],)*4, gold=8599-price)
                start = np.zeros((1080,1920,3), dtype='uint8')
                end = np.full_like(start, 100)
                buyer.next_frame = Mock(side_effect=[
                    (start, partial, set(plan.slots[:-1])), (end, final, set(plan.slots))])
                buyer.buy(start, before, plan)
                self.assertEqual(buyer.click.call_args_list.count(call((354,210))), 1)
                self.assertEqual(set(buyer.stock), set(plan.slots))
                self.assertEqual(buyer.next_frame.call_count, 2)

    def test_unexplained_amount_stops_and_partial_payment_times_out(self):
        item = entry(0, 'Crystalys', price=2000)[1]
        before = Reading((item,)*4, 8500, (0,0))
        partial = Reading((replace(item, price=200),)*4, 6700, (0,0))
        with self.assertRaisesRegex(Stop, 'вместо 2000 списано 1799'):
            verify_payment(before, replace(partial, gold=6701), 0, True)
        with patch('autotrader.smart.monotonic', side_effect=[0,3.1]):
            with self.assertRaisesRegex(Stop, 'списано 1800 из 2000'):
                self.buyer.read_when_ready('Crystalys', {7}, lambda: verify_payment(before, partial, 0, True))
        self.buyer.click.assert_not_called()

    def scroll(self, points, rolled):
        with (patch('autotrader.play.capture', return_value=Image.new('RGB',(114,520))),
              patch('autotrader.play.free_recipe', side_effect=points)):
            self.buyer.buy_scroll(354, entry(0,"Vladmir's Offering")[1], already_rolled=rolled)

    def test_edge_scroll_retries_dropped_wheel_then_waits_for_motion(self):
        self.scroll([(332,803)]*5 + [(332,775),(332,714),(332,714)], Mock(return_value=False))
        self.assertEqual(self.buyer.click.call_args_list,
                         [call((354,680),wheel=True)]*2 + [call((332,714))])

    def test_late_change_prevents_click_even_if_next_scroll_is_free(self):
        self.scroll([None,None,(332,714),(332,714)], Mock(side_effect=[False,True]))
        self.buyer.click.assert_called_once_with((354,680),wheel=True)

    def test_stationary_fully_visible_recipe_at_end_of_list(self):
        self.scroll([(332,803)]*11, Mock(return_value=False))
        self.assertEqual(self.buyer.click.call_args_list,
                         [call((354,680),wheel=True)]*3 + [call((332,803))])

    def test_no_unbounded_wheel_input(self):
        with patch('autotrader.smart.monotonic', side_effect=[0]*9+[4]):
            with self.assertRaisesRegex(Stop,'после прокрутки'):
                self.scroll([None]*30, Mock(return_value=False))
        self.assertEqual(self.buyer.click.call_args_list,[call((354,680),wheel=True)]*3)

    def replay_vladmir(self, *, pinned=False, wrong=False, delivered=True, timeout=False,
                       delay_frames=4, price=0, recipe_owned=False):
        buyer = self.buyer
        row = entry(0,"Vladmir's Offering",price=2450)
        plan = options([row],protected={2})[0]
        start = np.zeros((1080,1920,3),dtype='uint8')
        paper = np.zeros((36,50,3),dtype='uint8')
        paper[5:27,5:20] = 230
        frame = start.copy()
        frame[696:732,307:357] = paper[:,::-1] if wrong else paper
        before = Reading((row[1],)*4,7677,(0,0))
        offer = replace(row[1],price=price,owned=True,owned_count=4,pinned=pinned,recipe_owned=recipe_owned)
        pending = Reading((offer,)*4,5227,(0,0))
        final = replace(pending,offers=(entry(0,'Crystalys')[1],)*4)
        missing = frame, pending, set(plan.slots[:-1])
        ready = np.full_like(start,100), final, set(plan.slots)
        buyer.next_frame = Mock(side_effect=[missing]*delay_frames + ([ready] if delivered else [missing]*6))
        buyer.buy_scroll = Mock(return_value=paper)
        with (patch('autotrader.smart.free_recipe',return_value=(332,714)),
              patch('autotrader.smart.monotonic',side_effect=([0]*9+[4] if timeout else [0]*20))):
            buyer.buy(start,before,plan)

    def test_one_retry_on_two_matching_free_scroll_frames(self):
        self.replay_vladmir()
        self.buyer.buy_scroll.assert_called_once()
        self.assertEqual(self.buyer.click.call_args_list.count(call((332,714))),1)
        self.assertEqual(self.buyer.click.call_args_list.count(call((354,210))),1)
        self.assertIn(7,self.buyer.stock)

    def test_no_third_click_if_scroll_stays_missing(self):
        with self.assertRaisesRegex(Stop,'Жду свиток'):
            self.replay_vladmir(delivered=False,timeout=True)
        self.assertEqual(self.buyer.click.call_args_list.count(call((332,714))),1)
        self.assertNotIn(7,self.buyer.stock)

    def test_arrival_before_final_check_prevents_second_click(self):
        self.replay_vladmir(delay_frames=3)
        self.assertEqual(self.buyer.next_frame.call_count,4)
        self.assertNotIn(call((332,714)),self.buyer.click.call_args_list)
        self.assertIn(7,self.buyer.stock)

    def test_pin_wrong_parchment_price_or_ownership_blocks_retry(self):
        for args in ({'pinned':True},{'pinned':None},{'wrong':True},{'price':200},{'recipe_owned':True}):
            with self.subTest(args=args):
                self.buyer.stock.clear()
                self.replay_vladmir(**args)
                self.assertNotIn(call((332,714)),self.buyer.click.call_args_list)

    def test_protected_icon_is_rechecked_without_changing_baseline(self):
        initial, final = board({2}), board({1,2})
        bad = final.copy()
        bad[950:974,1193:1237] = (0,200,130)
        live = Live(None, Event(), Mock(), .125)
        live.wait = Mock()
        for frames, success in (([bad,final], True), ([bad]*3, False)):
            grab = Mock(side_effect=frames)
            def read():
                return new_slots(initial,grab(),{2})
            if success:
                self.assertEqual(live.read_when_ready('Inventory',(),read),{1})
            else:
                with self.assertRaisesRegex(Stop, r'ячейки \[2\]'):
                    live.read_when_ready('Inventory',(),read)
            self.assertEqual(grab.call_count,len(frames))

    def test_cursor_jitter_only(self):
        api = Mock()
        api.GetCursorPos.side_effect = [(102,98),(103,100)]
        with patch.dict('sys.modules',{'win32api':api}):
            check_cursor((100,100))
            with self.assertRaisesRegex(Stop,'после клика'):
                check_cursor((100,100),after=True)

    def test_initial_hover_clears_once_without_clicking(self):
        buyer = self.buyer
        buyer.baseline_slots = None
        read = Mock(side_effect=[InventoryHidden(), InventoryHidden(), 'ready'])
        self.assertEqual(buyer.read_when_ready('Shop',(),read), 'ready')
        buyer.move_to.assert_called_once_with(NEUTRAL)
        buyer.click.assert_not_called()

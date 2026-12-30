"""1.1.0. Replay HUD states and count the inputs without a running game."""
import threading
import unittest
from dataclasses import replace
from unittest.mock import Mock, call, patch

from PIL import Image

from autotrader.catalog import suggestion
from autotrader.inventory import purchase_slots, route, sale_order, slot_point
from autotrader.play import Live, Stop, candidate, group_plan, new_slots, personal_recipes, personal_slots
from autotrader.shop import Offer
from autotrader.vision import CENTERS, Reader, Reading, pixels, sample
from tests import test_prototype


def board(gear=()):
    return test_prototype.ControlTests.board(gear)


def offer(name, price=1500, owned=0, **kw):
    n,scroll=suggestion(name)
    return Offer(name,price,n,owned=bool(owned),owned_count=owned,has_recipe=scroll,**kw)


def reading(*items,gold=9900):
    return Reading(tuple(items)+(Offer("",-1,0),)*(4-len(items)),gold,(0,0))


def control(delay=.125):
    live=Live(None,threading.Event(),Mock(),delay)
    live.click=Mock()
    live.menu=Mock()
    live.wait=Mock(side_effect=AssertionError("unexpected retry"))
    return live


def cropper(*frames):
    frames=iter(frames)
    return lambda box: Image.fromarray(next(frames)).crop(box)


class InventoryTests(unittest.TestCase):
    def test_all_inventory_layouts(self):
        # Test every 15-bit arrangement against independent first-free lists.
        for mask in range(1<<15):
            free=[i for i in range(1,16) if not mask & (1<<(i-1))]
            gear=set(range(1,16))-set(free)
            for n in (1,3,6):
                spare=[i for i in free[n:] if i>=7]
                if not spare:
                    with self.assertRaises(ValueError):
                        route(n,gear)
                else:
                    self.assertEqual(route(n,gear),(*free[:n],spare[0]))
                if len(free)>=n:
                    self.assertEqual(route(n,gear,recipe_owned=True),tuple(free[:n]))

    def test_holes_are_filled_and_sold_without_touching_the_player(self):
        for gear,expected in [((1,3,5,7),(2,4,6,8)),
                              ((1,2,3,4,5,6,7,9,10,12,15),(8,11,13,14)),
                              ((1,3,4,6,7,8,9,11,13,15),(2,5,10,12))]:
            live=control()
            initial=board(gear)
            live.frame=Mock(return_value=(initial,reading(offer("Falcon Blade"))))
            with patch("autotrader.play.capture",side_effect=cropper(
                    board((*gear,expected[0])),board((*gear,*expected)))) as capture:
                live.cycle([True]*4)
            self.assertEqual(live.menu.call_args_list,[call(expected[0],"lock")]+
                             [call(i,"sell") for i in sale_order(expected)])
            live.frame.assert_called_once()
            self.assertEqual(capture.call_count,2)

    def test_moved_personal_item_or_unplanned_purchase_cancels_sale(self):
        gear={1,3,7}
        for final in ({1,2,4,7,8},{1,2,3,4,7,8,15}):
            live=control()
            live.frame=Mock(return_value=(board(gear),reading(offer("Sange"))))
            with patch("autotrader.play.capture",side_effect=cropper(board(gear|{2}),board(final))):
                with self.assertRaises(Stop):
                    live.cycle([True]*4)
            live.menu.assert_called_once_with(2,"lock")
        with self.assertRaises(Stop):
            new_slots(board(gear),board({1,3,4}),gear)

    def test_wrong_first_slot_never_gets_a_lock(self):
        live=control()
        live.frame=Mock(return_value=(board((2,)),reading(offer("Sange"))))
        with patch("autotrader.play.capture",side_effect=cropper(board((2,4)))):
            with self.assertRaises(Stop):
                live.cycle([True]*4)
        live.menu.assert_not_called()

    def test_personal_recipe_is_neither_a_part_nor_a_sale(self):
        for name in ("Sange","Phase Boots"):
            live=control()
            gear=set(range(7,16))
            item=offer(name,recipe_owned=True)
            slots=tuple(range(1,item.parts+1))
            self.assertEqual(purchase_slots(item,gear),slots)
            live.frame=Mock(return_value=(board(gear),reading(item)))
            with patch("autotrader.play.capture",side_effect=cropper(board(gear.union(slots)))):
                live.cycle([True]*4)
            self.assertEqual(live.click.call_args_list,[call((354,316)),call((354,210))])
            self.assertEqual(live.menu.call_args_list,[call(1,"lock")]+[call(i,"sell") for i in slots])
            self.assertIsNone(candidate(reading(replace(item,recipe_owned=False)),[True]*4,gear))

    def test_hidden_recipe_after_confirmed_reroll(self):
        for name in ("Sange","Phase Boots"):
            live=control()
            gear={7}
            item=offer(name)
            initial=board(gear)
            slots=list(range(1,item.parts+1))
            end=board(gear.union(slots))
            end[187:236,319:389]=255
            live.frame=Mock(side_effect=[(initial,reading(item))]+
                            [(end,reading(offer("Yasha"),gold=8400))]*2)
            live.wait=Mock()
            live.buy_scroll=Mock(wraps=live.buy_scroll)
            def grab(box):
                if box==(306,326,420,846):
                    return Image.new("RGB",(114,520))
                return Image.fromarray(end).crop(box)
            with patch("autotrader.play.capture",side_effect=grab):
                live.cycle([True]*4)
            self.assertEqual(live.click.call_args_list,[call((354,316)),call((354,210))])
            self.assertEqual(live.menu.call_args_list,[call(1,"lock")]+[call(i,"sell") for i in slots])

    def test_own_component_and_own_recipe_skip_both_clicks(self):
        live=control()
        gear={3,8}
        item=offer("Sange",owned=1,recipe_owned=True)
        live.frame=Mock(return_value=(board(gear),reading(item)))
        with patch("autotrader.play.capture",side_effect=cropper(board(gear|{1}))):
            live.cycle([True]*4)
        live.menu.assert_called_once_with(1,"sell")
        live.click.assert_called_once_with((354,210))

    def test_late_refresh_after_wheel_never_buys_another_scroll(self):
        live=control()
        live.wait=Mock()
        with patch("autotrader.play.capture",return_value=Image.new("RGB",(114,520))), \
             patch("autotrader.play.free_recipe",return_value=None):
            live.buy_scroll(354,offer("Phase Boots"),already_rolled=Mock(side_effect=[False,True]))
        live.click.assert_called_once_with((354,680),wheel=True)

    def test_fast_hidden_own_scroll_no_phantom_sale(self):
        live=control(None)
        live.wait=Mock()
        item=offer("Maelstrom",owned=1)
        base=board((2,8)),reading(item)
        end=board((1,2,8))
        end[187:236,319:389]=255
        live.frame=Mock(side_effect=[base,base]+[(end,reading(offer("Sange"),gold=8400))]*2)
        live.sell_batch=Mock()
        live.cycle([True]*4)
        self.assertEqual(live.sell_batch.call_args.args[2],[1])
        live.click.assert_called_once_with((354,210))


class RecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader=Reader()

    def test_real_parchment_in_sparse_slots(self):
        with Image.open(sample("162133")) as source:
            image=source.convert("RGB")
        # BKB parchment from shop. Backpack icons are desaturated.
        paper=image.crop((595,438,645,474))
        for slot,w,h in [(2,30,22),(9,30,15),(14,19,14)]:
            frame=image.copy()
            x,y=slot_point(slot)
            tile=paper.point(lambda p:min(255,p*3)).resize((2*w,2*h))
            if slot==9:
                tile=tile.convert("L").convert("RGB")
            frame.paste(tile,(x-w,y-h))
            a=pixels(frame)
            data=personal_recipes(a,self.reader.read(frame),personal_slots(a))
            self.assertEqual([o.recipe_owned for o in data.offers],[False,True,False,False])
            self.assertEqual(data.offers[1].owned_count,1)

    def test_green_label_on_scroll_is_not_an_owned_component(self):
        with Image.open(sample("162133")) as im:
            frame=im.convert("RGB")
        frame.paste(frame.crop((600,313,680,333)),(650,446))
        item=self.reader.read(frame).offers[1]
        self.assertTrue(item.recipe_owned)
        self.assertEqual(item.owned_count,1)

    def test_unrelated_items_and_relics_do_not_match(self):
        for tag in ("160400","162133","173042","195535"):
            with Image.open(sample(tag)) as im:
                a=pixels(im)
                result=personal_recipes(a,self.reader.read(im),personal_slots(a))
                self.assertFalse(any(o.recipe_owned for o in result.offers))


class GroupTests(unittest.TestCase):
    items=("Sange","Yasha","Kaya","Maelstrom")

    def test_budget_capacity_pins_and_recipe_boundaries(self):
        offers=[offer(n) for n in self.items]
        def plan(gear=(),budget=9900):
            return group_plan(reading(*offers,gold=budget),range(4),set(gear))
        self.assertEqual(plan(),(0,1,2,3))
        self.assertEqual(plan(budget=4500),(0,1))
        self.assertEqual(plan({2,4,7,12}),(0,1,2))
        for blocked in (replace(offers[1],pinned=True),replace(offers[1],pinned=None),
                        replace(offers[1],recipe_owned=True),offers[0],offer("Sange and Yasha")):
            offers[1]=blocked
            self.assertEqual(plan(),(0,))

    def test_four_columns_two_phases_one_sale_queue(self):
        live=control()
        start=[offer(n) for n in self.items]
        frames=[(board(),reading(*start))]
        held={1,2,3,4}
        current=[replace(o,owned=True,owned_count=1,price=1000) for o in start]
        frames.append((board(held),reading(*current,gold=7900)))
        for i,parts in enumerate(((5,7),(6,8),(9,10),(11,12))):
            held.update(parts)
            current[i]=offer("Bracer")
            a=board(held)
            for x in CENTERS[:i+1]:
                a[187:236,x-35:x+35]=255
            frames.append((a,reading(*current,gold=6900-1000*i)))
        live.frame=Mock(side_effect=frames)
        with patch("autotrader.play.capture",side_effect=cropper(*[board(range(1,i+1)) for i in range(1,5)])):
            self.assertEqual(live.group([0,1,2,3]),list(enumerate(self.items)))
        self.assertEqual(live.click.call_args_list,[call((x,y)) for y in (316,210) for x in CENTERS])
        self.assertEqual(live.menu.call_args_list,[call(i,"lock") for i in range(1,5)]+
                         [call(i,"sell") for i in (12,11,10,1,2,3,4,5,6,7,8,9)])
        self.assertEqual(live.previous_gold,9900)

    def test_shared_hammer_reuses_one_lock_and_one_slot(self):
        live=control()
        a,b=offer("Maelstrom"),offer("Black King Bar")
        initial=board()
        seed=board((1,)),reading(offer(a.name,900,1),offer(b.name,900,1),gold=9300)
        first=board((1,2,7))
        first[187:236,319:389]=255
        end=board((1,2,3,7,8))
        end[187:236,621:691]=255
        live.frame=Mock(side_effect=[(initial,reading(a,b)),seed,
                        (first,reading(offer("Yasha"),offer(b.name,900,1),gold=8400)),
                        (end,reading(offer("Yasha"),offer("Bracer"),gold=7500))])
        with patch("autotrader.play.capture",side_effect=cropper(seed[0])):
            live.group([0,1])
        self.assertEqual(live.click.call_args_list,[call((354,316)),call((354,210)),call((656,210))])
        self.assertEqual(live.menu.call_args_list,[call(1,"lock")]+[call(i,"sell") for i in (1,2,3,7,8)])

    def test_overlap_in_second_part_and_separate_scroll(self):
        # Phase Boots and Falcon Blade share Blades of Attack. Only the final
        # offer shown in the shop tells us if the discount really applied.
        live=control()
        a,b=offer("Phase Boots",2400),offer("Falcon Blade",2000)
        gear={2,4,8}
        steps=[(board(gear),reading(a,b)),
               (board(gear|{1}),reading(offer(a.name,1900,1),b,gold=9400)),
               (board(gear|{1,3}),reading(offer(a.name,1500,2),offer(b.name,1600,1),gold=9000))]
        first=board(gear|{1,3,5,7})
        first[187:236,319:389]=255
        last=board(gear|{1,3,5,6,7,9,10})
        last[187:236,621:691]=255
        live.frame=Mock(side_effect=steps+[
            (first,reading(offer("Bracer"),offer(b.name,1600,1),gold=7500)),
            (last,reading(offer("Bracer"),offer("Kaya"),gold=5900))])
        live.buy_scroll=Mock()
        with patch("autotrader.play.capture",side_effect=cropper(steps[1][0],steps[2][0])):
            live.group([0,1])
        live.buy_scroll.assert_called_once()
        self.assertEqual(live.menu.call_args_list,[call(1,"lock"),call(3,"lock")]+
                         [call(i,"sell") for i in (10,1,3,5,6,7,9)])

    def test_group_stops_on_unexpected_seed_without_selling(self):
        live=control()
        live.frame=Mock(return_value=(board(),reading(offer("Sange"),offer("Yasha"))))
        with patch("autotrader.play.capture",side_effect=cropper(board({1}),board({1,3}))):
            with self.assertRaisesRegex(Stop,"вне расчётных"):
                live.group([0,1])
        live.menu.assert_called_once_with(1,"lock")

    def test_hidden_recipe_is_not_sold_in_a_group(self):
        live=control()
        live.wait=Mock()
        gear={8}
        first=board(gear|{1,2,3})
        first[187:236,319:389]=255
        end=board(gear|{1,2,3,4,7})
        end[187:236,621:691]=255
        after=(first,reading(offer("Kaya"),offer("Yasha",900,1),gold=7800))
        live.frame=Mock(side_effect=[
            (board(gear),reading(offer("Sange"),offer("Yasha"))),
            (board(gear|{1,2}),reading(offer("Sange",900,1),offer("Yasha",900,1),gold=8700)),
            after,after,(end,reading(offer("Kaya"),offer("Bracer"),gold=6900))])
        with patch("autotrader.play.capture",side_effect=cropper(board(gear|{1}),board(gear|{1,2}))):
            live.group([0,1])
        self.assertEqual(live.menu.call_args_list,[call(1,"lock"),call(2,"lock")]+
                         [call(i,"sell") for i in (1,2,3,4,7)])

    def test_f8_between_seeds_does_not_queue_sale(self):
        live=Live(None,threading.Event(),Mock(),.15)
        live.frame=Mock(return_value=(board(),reading(offer("Sange"),offer("Yasha"))))
        live.menu=Mock(side_effect=lambda *_:live.cancelled.set())
        def click(point):
            if live.cancelled.is_set():
                live.guard()
        live.click=Mock(side_effect=click)
        with patch("autotrader.play.capture",side_effect=cropper(board((1,)))):
            with self.assertRaisesRegex(Stop,"Остановлено"):
                live.group([0,1])
        live.menu.assert_called_once_with(1,"lock")

    def test_no_room_for_group_falls_back_to_one_without_another_scan(self):
        live=control()
        gear=set(range(1,12))
        live.frame=Mock(return_value=(board(gear),reading(offer("Sange"),offer("Kaya"))))
        with patch("autotrader.play.capture",side_effect=cropper(board(gear|{12,13,14}))):
            self.assertEqual(live.group([0,1]),[(0,"Sange")])
        live.frame.assert_called_once()
        self.assertEqual(live.menu.call_args_list,[call(12,"lock"),call(14,"sell"),
                                                 call(13,"sell"),call(12,"sell")])

    def test_pin_change_aborts_before_main_click(self):
        live=control()
        a,b=offer("Kaya"),offer("Yasha")
        live.frame=Mock(side_effect=[(board(),reading(a,b)),(board((1,2)),reading(
            offer("Kaya",800,1,pinned=True),offer("Yasha",800,1),gold=8500))])
        with patch("autotrader.play.capture",side_effect=cropper(board((1,)),board((1,2)))):
            with self.assertRaises(Stop):
                live.group([0,1])
        self.assertEqual(live.click.call_args_list,[call((354,316)),call((656,316))])
        self.assertEqual(live.menu.call_args_list,[call(1,"lock"),call(2,"lock")])

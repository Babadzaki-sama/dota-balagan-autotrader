import tempfile
import threading
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch, call

import numpy as np
from PIL import Image, ImageEnhance

from autotrader.inventory import CENTERS as SLOTS, route, sell_point, slot_point
from autotrader.play import Live, Stop, NoOffer, NEUTRAL, menu_box, candidate, empty_inventory, free_recipe, menu_target
from autotrader.play import changed_slots, inventory_offset, menu_highlighted, personal_slots, STASH
from autotrader.vision import CENTERS, HUD, Reader, Reading, pin_state, pixels, sample
from autotrader.shop import Offer
from autotrader.titles import templates


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Reader()

    def test_photos(self):
        cases = {
            "150211": (784, [3000,2138,2500,1650]),
            "160351": (1040, [2500,2050,2388,1950]),
            "160356": (None, [2500,2050,2388,1950]),
            "160400": (1040, [2500,2050,2388,1950]),
            "162111": (415, [7300,4700,1600,2175]),
            "162127": (None, [3200,2450,1600,2175]),
            "162133": (415, [3200,2450,1600,2175]),
            "173028": (3071, [2298,2526,3138,2424]),
            "173042": (647, [2298,2526,3138,2728]),
            "195535": (170, [1850,2500,1013,3500]),
            "lock 1": (334, [1550,2200,6475,3300]),
            "lock 2": (334, [1550,2200,6475,3300]),
        }
        for tag, (balance, prices) in cases.items():
            with self.subTest(tag=tag), Image.open(sample(tag)) as im:
                result = self.reader.read(im)
                self.assertEqual(result.gold, balance)
                self.assertEqual([o.price for o in result.offers], prices)
                self.assertTrue(all(o.name for o in result.offers))
                pins = {2,3} if tag.startswith("1621") else {1,2} if tag.startswith("lock") else set()
                self.assertEqual([o.pinned for o in result.offers],[i in pins for i in range(4)])

    def test_compressed_pins_and_relic_glow(self):
        for tag,expected in (("162133",[False,False,True,True]),
                             ("173042",[False]*4),("195535",[False]*4)):
            with self.subTest(tag=tag), Image.open(sample(tag)) as im, BytesIO() as buf:
                im.crop((0,140,1350,180)).save(buf,format="WEBP",quality=70)
                with Image.open(buf) as strip:
                    a = pixels(strip)
                    self.assertEqual([pin_state(a,x,-140) for x in CENTERS],expected)

    def test_pin_scan_excludes_cheapest_unknown_and_all_pinned(self):
        with Image.open(sample("160400")) as im, Image.open(sample("162133")) as other:
            pin = other.crop((943,143,973,173))
            free = im.crop((1245,143,1275,173))
            def read():
                return Reading(self.reader.read(im).offers,9000,(0,0))
            allowed = [True]*4
            self.assertEqual(candidate(read(),allowed),3)
            im.paste(pin,(1245,143))
            self.assertEqual(candidate(read(),allowed),1)
            im.paste("black",(641,143,671,173))
            mixed = read()
            self.assertIsNone(mixed.offers[1].pinned)
            self.assertEqual(candidate(mixed,allowed),2)
            for x in CENTERS:
                im.paste(pin,(x-15,143))
            pinned = read()
            self.assertTrue(all(o.pinned for o in pinned.offers))
            live = Live(None,threading.Event(),lambda *_:None,.075)
            with (patch.object(live,"frame",return_value=(pixels(im),pinned)),
                  patch.object(live,"click") as click,patch.object(live,"menu") as menu):
                for columns in (allowed,[True,False,False,False]):
                    with self.assertRaises(NoOffer):
                        live.cycle(columns)
                click.assert_not_called()
                menu.assert_not_called()
            im.paste(free,(1245,143))
            self.assertEqual(candidate(read(),allowed),3)
            self.assertIsNone(candidate(read(),[True,True,True,False]))

    def test_switch_columns(self):
        with Image.open(sample("160400")) as im:
            a,b=im.crop((210,106,498,280)),im.crop((512,106,800,280))
            im.paste(a,(512,106))
            im.paste(b,(210,106))
            offers=self.reader.read(im).offers
            self.assertEqual([(o.name,o.price) for o in offers[:2]],
                             [("Mask of Madness",2050),("Sange",2500)])

    def test_menu_and_occupied_slots(self):
        for tag, command, opposite in [("lock 1","unlock","lock"),("lock 2","lock","unlock")]:
            with Image.open(sample(tag)) as im:
                a=pixels(im)
                self.assertIsNotNone(menu_target(a,2,command))
                self.assertIsNone(menu_target(a,2,opposite))
                self.assertIsNotNone(menu_target(a,2,"sell"))
                self.assertFalse(empty_inventory(a))

    def test_dim_unhovered_command_in_first_slot(self):
        with Image.open(sample("lock 2")) as source:
            frame=Image.new("RGB",(1920,1080))
            frame.paste(source.crop((1250,884,1454,1048)),(1170,884))
            row=frame.crop((1181,938,1309,954))
            frame.paste(ImageEnhance.Brightness(row).enhance(.65),(1181,938))
            a=pixels(frame)
            self.assertEqual(menu_target(a,1,"lock"),(1245,946))
            self.assertIsNone(menu_target(a,1,"unlock"))
            frame.paste("black",(1170,884,1374,925))
            self.assertIsNone(menu_target(pixels(frame),1,"lock"))

    def test_menu_waits_without_reopening(self):
        live=Live(None,threading.Event(),lambda *_:None,.35)
        point=(1245,946)
        with (patch.object(live,"click") as click, patch.object(live,"wait"),patch.object(live,"move_to"),
              patch("autotrader.play.menu_highlighted",return_value=True),
              patch("autotrader.play.capture",return_value=Image.new("RGB",(1,1))),
              patch("autotrader.play.MenuFrame.target",side_effect=[None,point,None,point,point])):
            live.menu(1,"lock")
            self.assertEqual(click.call_args_list,[call((1150,962),right=True),call(point,menu_row=True)])

    def test_command_highlight(self):
        with Image.open(sample("lock 2")) as source:
            a=pixels(source)
            self.assertTrue(menu_highlighted(a,menu_target(a,2,"lock")))
            self.assertFalse(menu_highlighted(a,menu_target(a,2,"sell")))
            box=menu_box(2)
            crop=pixels(source.crop(box))
            for command in ("lock","sell"):
                target=menu_target(crop,2,command,cropped=True)
                self.assertEqual(target,menu_target(a,2,command))
                self.assertEqual(menu_highlighted(crop,(target[0]-box[0],target[1]-box[1])),
                                 menu_highlighted(a,target))

    def test_occupied_and_green_banner(self):
        with Image.open(sample("195535")) as im:
            self.assertEqual([o.owned for o in self.reader.read(im).offers],[False,False,True,False])
            cards = pixels(im)[288:843,826:1090]
            self.assertEqual(self.reader.owned_count(np.vstack((cards,cards))),2)

    def test_inventory_alignment(self):
        for tag,dx,count in [("160400",-16,1),("195535",14,3),("162133",0,7),("173042",56,9)]:
            with Image.open(sample(tag)) as im:
                a=pixels(im)
                self.assertEqual(inventory_offset(a),dx)
                self.assertEqual(personal_slots(a),set(range(1,count+1)))

    def test_stash_menu_on_left_and_right(self):
        for slot,x in [(10,1695),(15,1660)]:
            for tag,command,wrong in [("lock 1","unlock","lock"),("lock 2","lock","unlock")]:
                with Image.open(sample(tag)) as im:
                    frame=Image.new("RGB",(1920,1080))
                    frame.paste(im.crop((1250,884,1454,1048)),(x,865))
                a=pixels(frame)
                self.assertEqual(menu_target(a,slot,"sell",56),(x+41,967))
                self.assertIsNotNone(menu_target(a,slot,command,56))
                self.assertIsNone(menu_target(a,slot,wrong,56))
                frame.paste("black",(x,865,x+204,910))
                self.assertEqual(menu_target(pixels(frame),slot,"sell"),(x+41,967))

    def test_stash_icons_from_game(self):
        with Image.open(sample("162133")) as im, Image.open(sample("lock 1")) as gear:
            before=pixels(im)
            after=before.copy()
            after[905:935,1650:1904]=pixels(gear)[905:935,1650:1904]
            self.assertEqual(personal_slots(after),{1,2,3,4,5,6,7,10,11,12})
            self.assertEqual(changed_slots(before,after),{10,11,12})

    def test_black(self):
        with self.assertRaises(ValueError):
            self.reader.read(Image.new("RGB",(1920,1080)))

    def test_scroll_art_does_not_count_as_digits(self):
        with Image.open(sample("160400")) as source:
            frame=Image.new("RGB",(1920,1080))
            frame.paste(source.crop((381,252,420,268)),(669,544))
            self.assertIsNone(free_recipe(pixels(frame),656,self.reader))
            frame.paste((143,96,42),(617,532,658,566))
            frame.paste((234,166,80),(630,548,634,555))
            target=free_recipe(pixels(frame),656,self.reader)
            self.assertIsNotNone(target)
            crop=pixels(frame.crop((608,326,722,846)))
            self.assertEqual(free_recipe(crop,656,self.reader,origin=(608,326)),target)
            self.assertTrue(617 <= target[0] <= 658 and 532 <= target[1] <= 566)

    def test_local_training(self):
        with tempfile.TemporaryDirectory() as tmp, patch("autotrader.vision.PERSONAL",Path(tmp)/"icons.json"):
            with Image.open(sample("160400")) as im:
                im.paste(im.crop((222,292,292,341)),(319,187))
                reader=Reader()
                if len(templates()[0]):
                    self.assertEqual(reader.read(im).offers[0].name,"Sange")
                im.paste("black",(215,120,493,145))
                self.assertFalse(reader.read(im).offers[0].name)
                reader.learn(im,0,"Phase Boots")
                self.assertEqual(Reader().read(im).offers[0].name,"Phase Boots")


class ControlTests(unittest.TestCase):
    @staticmethod
    def board(occupied=(),new=False):
        with Image.open(sample("162133")) as im:
            a=pixels(im).copy()
        if new:
            with Image.open(sample("195535")) as im:
                a[187:236,319:389]=pixels(im)[187:236,319:389]
        for i,(x,y) in SLOTS.items():
            tile=np.asarray(HUD["empty"][i-1]).repeat(4,0).repeat(4,1)
            a[y-12:y+12,x-22:x+22]=(160,30,20) if i in occupied else tile
        for i,x in STASH.items():
            if i in occupied:
                a[908:932,x-16:x+16]=(120,50,20)
        return a

    def test_game_sequence_without_input(self):
        for separate in (True,False):
            with self.subTest(separate=separate):
                self.sequence(separate)

    def test_lock_verification_is_opt_in_and_skips_personal_parts(self):
        self.sequence(False,verify=True)
        self.sequence(True,gear=(1,),owned=1,verify=True)

    def test_lock_scan_uses_175ms_and_does_not_click_unlock(self):
        for delay in (None,.075,.15,1):
            with self.subTest(delay=delay):
                live=Live(None,threading.Event(),lambda *_:None,delay)
                api=Mock()
                api.GetCursorPos.side_effect=[slot_point(1),NEUTRAL]
                target=(1211,946)
                waits=[]
                scans=[]
                def capture_menu(box):
                    scans.append(waits[-1])
                    return Image.new("RGB",(1,1))
                with (patch.dict("sys.modules",{"win32api":api,"win32con":Mock()}),
                      patch.object(live,"guard",return_value=(0,0)),
                      patch.object(live,"wait",side_effect=waits.append),
                      patch("autotrader.play.capture",side_effect=capture_menu),
                      patch("autotrader.play.MenuFrame.target",side_effect=[None,target])):
                    live.menu(1,"unlock")
                self.assertEqual(scans,[.175,.175])
                self.assertEqual(waits.count(.175),2)
                self.assertEqual(api.SetCursorPos.call_args_list,[call(slot_point(1)),call(NEUTRAL)])
                self.assertEqual(live.delay,.05 if delay is None else delay)

    def test_sell_points_for_all_rows_and_stash_direction(self):
        for dx in (-16,0,56):
            for slot in SLOTS:
                x,_=SLOTS[slot]
                y=986 if slot <= 3 else 1018
                self.assertEqual(sell_point(slot,dx),(x+dx+120,y))
            for slot,x in zip(STASH,(1792,1594,1636,1678,1720,1762)):
                self.assertEqual(sell_point(slot,dx),(x,942))

    def test_normal_sale_uses_two_clicks_per_slot_without_capture(self):
        live=Live(None,threading.Event(),lambda *_:None,.15)
        live.dx=-16
        order=(11,10,5,6,7,8,9)
        with (patch.object(live,"click") as click,patch.object(live,"wait") as wait,
              patch.object(live,"locate_menu") as locate,patch("autotrader.play.capture") as grab):
            live.sell_in_order(order)
            expected=[]
            for slot in order:
                expected.extend([call(slot_point(slot,-16),right=True),
                                 call(sell_point(slot,-16),menu_row=True)])
            self.assertEqual(click.call_args_list,expected)
            self.assertEqual(wait.call_count,len(order))
            self.assertAlmostEqual(wait.call_args.args[0],.1)
            locate.assert_not_called()
            grab.assert_not_called()

    def test_stop_between_right_click_and_sale(self):
        live=Live(None,threading.Event(),lambda *_:None,.15)
        with (patch.object(live,"click") as click,patch.object(live,"wait",side_effect=Stop("F8"))):
            with self.assertRaisesRegex(Stop,"F8"):
                live.sell_in_order([7,8])
            click.assert_called_once_with(slot_point(7),right=True)

    def test_falcon_blade_at_150ms_does_not_skip_or_double_sell_scroll(self):
        self.sequence(False, gear=range(1,6), slots=(6,7,8,9),
                      product=("Falcon Blade",1456))

    def test_falcon_blade_75ms_guards_only_the_selected_column_and_new_slots(self):
        initial=self.board((1,2,3))
        item=Offer("Falcon Blade",1625,3,has_recipe=True)
        reading=Reading((Offer("A",4200,3),Offer("D",3500,3),item,Offer("B",4638,3)),82609,(0,0))
        icon=Image.fromarray(initial[187:236,923:993]//2)
        partial=self.board(range(1,5))
        complete=self.board(range(1,8))
        for delay,case in [(.075,"covered"),(.075,"late"),(.075,"miss"),(.1,"off"),
                           (.11,"off"),(.125,"off"),(.15,"off")]:
            with self.subTest(delay=delay,case=case):
                live=Live(None,threading.Event(),lambda *_:None,delay)
                def capture_box(box):
                    if box==(923,187,993,236):
                        return Image.new("RGB",(70,49)) if case=="covered" else icon
                    self.assertEqual(box,(1040,895,initial.shape[1],initial.shape[0]))
                    if case=="miss" and grab.call_count>2:
                        raise Stop("F8")
                    return Image.fromarray(partial if grab.call_count==2 else complete).crop(box)
                with (patch.object(live,"frame",return_value=(initial,reading)) as frame,
                      patch("autotrader.play.capture",side_effect=capture_box) as grab,
                      patch.object(live,"click") as click,patch.object(live,"menu") as menu,
                      patch.object(live,"wait")):
                    if case in ("covered","miss"):
                        with self.assertRaisesRegex(Stop,"иконка" if case=="covered" else "F8"):
                            live.cycle([True]*4)
                        menu.assert_called_once_with(4,"lock")
                    else:
                        self.assertEqual(live.cycle([True]*4),item.name)
                        self.assertEqual(menu.call_args_list,[call(4,"lock")]+
                                         [call(i,"sell") for i in (4,5,6,7)])
                    frame.assert_called_once()
                    self.assertEqual(click.call_args_list,[call((958,316))]+
                                     ([] if case=="covered" else [call((958,210))]))
                    self.assertEqual(grab.call_count,{"covered":1,"late":3,"miss":3,"off":1}[case])

    def test_normal_one_frame_per_reroll_and_guard_before_next_buy(self):
        item=Offer("Oblivion Staff",1563,3,has_recipe=False)
        board=self.board()
        def frame(a,gold=25416):
            return a,Reading((item,)*4,gold,(0,0))
        for second,error in [(frame(board),None),(frame(self.board((7,))),"изменились"),
                             (frame(board,25407),"Баланс не восстановлен")]:
            live=Live(None,threading.Event(),lambda *_:None,.15)
            with (patch.object(live,"frame",side_effect=[frame(board),second]) as grab,
                  patch.object(live,"menu") as menu,patch.object(live,"click") as click,
                  patch.object(live,"buy_scroll") as scroll,patch.object(live,"wait") as wait):
                live.cycle([True]*4)
                if error:
                    with self.assertRaisesRegex(Stop,error):
                        live.cycle([True]*4)
                else:
                    live.cycle([True]*4)
                count=1 if error else 2
                self.assertEqual(grab.call_count,2)
                self.assertEqual(click.call_args_list,[call((354,316)),call((354,210))]*count)
                self.assertEqual(scroll.call_count,count)
                self.assertEqual(menu.call_args_list.count(call(7,"sell")),count)
                wait.assert_not_called()

    def test_normal_hover_is_retried_only_before_next_purchase(self):
        for slot in (2,8):
            live=Live(None,threading.Event(),lambda *_:None,.15)
            before=self.board()
            transient=before.copy()
            x,y=SLOTS[slot]
            transient[y-12:y+12,x-22:x+22]+=12
            reading=Reading((Offer("Sange",2000,2,has_recipe=True),)*4,26091,(0,0))
            frames=[(a,reading) for a in (before,transient,before)]
            api=Mock()
            with (patch.dict("sys.modules",{"win32api":api}),
                  patch.object(live,"frame",side_effect=frames) as grab,
                  patch.object(live,"menu") as menu,patch.object(live,"click"),
                  patch.object(live,"move_to") as move,patch.object(live,"wait")):
                live.cycle([True]*4)
                grab.assert_called_once()
                live.park_from=api.GetCursorPos.return_value=(1210,1040)
                live.cycle([True]*4)
                move.assert_called_once_with(NEUTRAL)
                self.assertEqual(menu.call_args_list.count(call(7,"sell")),2)

    def test_scroll_waits_in_crop_and_stops_without_reclick(self):
        live=Live(None,threading.Event(),lambda *_:None,.15)
        item=Offer("Example",1300,5,has_recipe=False)
        with (patch("autotrader.play.capture",return_value=Image.new("RGB",(114,520))) as grab,
              patch("autotrader.play.free_recipe",side_effect=[None]*20+[(332,714)]*2+[None]),
              patch.object(live,"click") as click,patch.object(live,"frame") as full):
            with patch.object(live,"wait"):
                live.buy_scroll(354,item)
            self.assertEqual(click.call_args_list,[call((354,680),wheel=True),call((332,714))])
            self.assertEqual(grab.call_args_list,[call((306,326,420,846))]*22)
            live.cancelled.set()
            with self.assertRaisesRegex(Stop,"Остановлено"):
                live.buy_scroll(354,Offer("Example",1300,3,has_recipe=False))
            self.assertEqual(click.call_count,2)
            full.assert_not_called()

    def test_three_parts_scroll_only_if_hidden_and_wait_for_motion(self):
        item=Offer("Soul Booster",2050,3,owned=True,owned_count=1,has_recipe=False)
        target=(936,793)
        for delay in (.075,.1):
            for points,expected in [
                ([target],[call(target)]),
                ([None,target],[call(target)]),
                ([None,None,(936,814),target,target],[call((958,680),wheel=True),call(target)]),
            ]:
                with self.subTest(delay=delay,points=points):
                    live=Live(None,threading.Event(),lambda *_:None,delay)
                    with (patch("autotrader.play.capture",return_value=Image.new("RGB",(114,520))),
                          patch("autotrader.play.free_recipe",side_effect=points),
                          patch.object(live,"click") as click,patch.object(live,"wait")):
                        live.buy_scroll(958,item)
                        self.assertEqual(click.call_args_list,expected)

    def test_batch_rejects_unexpected_slot_without_clicking(self):
        live=Live(None,threading.Event(),lambda *_:None,None)
        before=self.board(range(1,6))
        purchased=self.board(range(1,10))
        unexpected=self.board((1,2,3,4,5,7,9))
        live.sell_targets={i:(1250,990) for i in range(6,10)}
        with (patch("autotrader.play.capture",return_value=Image.fromarray(unexpected)),
              patch.object(live,"click") as click,self.assertRaisesRegex(Stop,"изменилось")):
            live.sell_batch(before,purchased,[6,7,8,9],3000)
        click.assert_not_called()

    def test_fast_maelstrom_repricing(self):
        item=Offer("Maelstrom",3025,2,has_recipe=True)
        other=Offer("Satanic",5550,3,has_recipe=False)
        for price,extra,valid in [(5607,9,True),(5550,9,False),(5607,900,False)]:
            live=Live(None,threading.Event(),lambda *_:None,None)
            initial=self.board()
            before=Reading((item,other,other,other),99999,(0,0))
            first=Offer(item.name,1425,2,owned=True,owned_count=1,has_recipe=True)
            step=Reading((first,other,other,other),98399,(0,0))
            new=Offer("Satanic",price,3,has_recipe=False)
            after=Reading((new,)*4,99999-item.price-extra,(0,0))
            frames=[(initial,before)]*2+[(self.board((1,)),step)]*2+[(self.board((1,2,7),True),after)]
            with (patch.object(live,"frame",side_effect=frames),patch.object(live,"wait"),
                  patch.object(live,"click"),patch.object(live,"menu"),patch.object(live,"sell_batch") as sales):
                if valid:
                    self.assertEqual(live.cycle([True]*4),item.name)
                    sales.assert_called_once()
                else:
                    with self.assertRaisesRegex(Stop,"без подтверждения"):
                        live.cycle([True]*4)
                    sales.assert_not_called()

    def test_owned_gloves_and_unrelated_gear(self):
        self.sequence(True,gear=(1,),owned=1)
        self.sequence(False,gear=(1,7,10))

    def test_fast_rejects_unexpected_purchase_slots(self):
        live=Live(None,threading.Event(),lambda *_:None,None)
        item=Offer("Power Treads",1277,3,owned=True,owned_count=1,has_recipe=False)
        for gear,slots in [((1,),(2,3,7)),(range(1,8),(8,9,10))]:
            wrong=self.board((*gear,*slots[1:],15),True)
            with (patch.object(live,"frame",return_value=(wrong,Reading((item,)*4,2000,(0,0)))),
                  self.assertRaisesRegex(Stop,"Продажа отменена")):
                live.purchase_state(self.board(gear),0,item,slots,allow_scroll=True,start_gold=3277)

    def test_fast_crozier_waits_for_column_without_buying_again(self):
        live=Live(None,threading.Event(),lambda *_:None,None)
        gear=(1,2,3,4)
        item=Offer("Crella's Crozier",1425,2,owned=True,owned_count=1,has_recipe=True)
        def frame(slots,gold,offer):
            a=self.board((*gear,*slots))
            if offer!=item:
                a[187:236,621:691]=a[187:236,319:389]
            offers=(Offer("Dagon",-1 if offer.price<0 else 4550,3),offer,
                    Offer("Black King Bar",3800,2),Offer("Satanic",6350,3))
            return a,Reading(offers,gold,(0,0))
        initial=frame((),13418,item)
        unreadable=frame((5,7),11993,Offer("",-1,0))
        new=Offer("New",2500,2,has_recipe=True)
        ready=frame((5,7),11993,new)
        frames=[initial,initial,unreadable,ready]
        with (patch.object(live,"frame",side_effect=frames),patch.object(live,"wait") as wait,
              patch.object(live,"menu") as menu,patch.object(live,"click") as click,
              patch.object(live,"sell_batch") as sales):
            self.assertEqual(live.cycle([True]*4),item.name)
            click.assert_called_once_with((656,210))
            menu.assert_not_called()
            self.assertEqual(sales.call_args.args[2],[5,7])
            self.assertEqual(wait.call_args_list,[call(.02),call(.02)])
        with (patch.object(live,"frame",side_effect=[initial,initial]+[unreadable]*25),
              patch.object(live,"wait",side_effect=[None]*25+[Stop("F8")]),patch.object(live,"menu") as menu,
              patch.object(live,"click") as click):
            with self.assertRaisesRegex(Stop,"F8"):
                live.cycle([True]*4)
            click.assert_called_once_with((656,210))
            menu.assert_not_called()

    def test_recipe_skips_open_main_slots(self):
        for extra,scroll in [((),7),((7,),8),((7,8),9),((7,8,9),10),((7,8,9,10),11)]:
            gear=(1,2,3,4,*extra)
            self.assertEqual(route(2,gear,1),(5,scroll))
            self.assertEqual(route(2,gear,2),(scroll,))
        self.sequence(False,gear=(1,2,3,4,7,8,9,10),owned=1,slots=(5,11),order=(11,5),
                      product=("Crella's Crozier",1425))

    def test_stash_overflow(self):
        self.sequence(False,gear=range(1,8),slots=(8,9,10),order=(10,8,9),product=("Bracer",1005))
        self.sequence(False,gear=range(1,8),slots=(8,9,10,11),order=(11,10,8,9),
                      product=("Veil of Discord",2700))
        self.sequence(True,gear=range(1,11),slots=(11,12,13),order=(13,12,11))
        self.sequence(True,gear=range(1,11),owned=1,slots=(11,12,13),order=(13,12,11))

    def sequence(self, separate, gear=(), owned=0, slots=None, order=None, product=None, verify=False):
        events=[]
        check=threading.Event()
        live=Live(None,threading.Event(),lambda k,v:events.append((k,v)),.15,verify_lock=check)
        if verify:
            check.set()
        name,price=product or (("Power Treads",1277) if owned else ("Maelstrom",3025))
        slots=slots or ((2,3,8 if 7 in gear else 7) if gear else (1,2,7))
        order=order or slots
        parts=len(slots)-1+owned
        item=Offer(name,price,parts,owned=bool(owned),owned_count=owned,has_recipe=not separate)
        initial=self.board(gear),Reading((item,)*4,99999,(0,0))
        h,w=initial[0].shape[:2]
        inventory_box=(1040,895,w,h)
        def grab_box(box):
            if box==inventory_box:
                return Image.fromarray(self.board((*gear,*slots))).crop(box)
            return Image.new("RGB",(114,520))
        with (patch.object(live,"frame",side_effect=[initial]) as frame,
              patch.object(live,"wait") as wait,patch.object(live,"menu") as menu,
              patch.object(live,"click") as click,
              patch("autotrader.play.capture",side_effect=grab_box) as grab,
              patch("autotrader.play.free_recipe",return_value=(321,600))):
            self.assertEqual(live.cycle([True]*4),name)
            frame.assert_called_once()
            wait.assert_not_called()
            self.assertEqual(grab.call_args_list,([call((306,326,420,846))] if separate else [])+
                             ([call(inventory_box)] if gear else []))
            lock=[] if owned else [call(slots[0],"lock")]
            if verify and not owned:
                lock.append(call(slots[0],"unlock"))
            self.assertEqual(menu.call_args_list,lock+[call(i,"sell") for i in order])
            self.assertIn(("inventory",frozenset(gear)),events)
            states=[value for key,value in events if key=="purchased"]
            expected=[] if owned else [{slots[0]}]
            if separate:
                expected.append(set(slots[:-1]))
            expected.extend(set(order[i:]) for i in range(len(order)+1))
            self.assertEqual(states,expected)
            self.assertTrue(all(state.isdisjoint(gear) for state in states))
            self.assertEqual(click.call_args_list,([] if owned else [call((354,316))])+[call((354,210))]+
                             ([call((321,600))] if separate else []))

    def test_personal_gear_with_gaps(self):
        for gear in ((2,),(8,),(11,)):
            self.assertEqual(personal_slots(self.board(gear)),set(gear))
            self.assertTrue(set(route(3,gear)).isdisjoint(gear))

    def test_capacity(self):
        self.assertEqual(route(3,{1},1),(2,3,7))
        self.assertEqual(route(3,{1,2,3,4,5,7,10},1),(6,8,9))
        self.assertEqual(route(3,{1,2,7},3),(8,))
        self.assertEqual(route(3,range(1,8)),(8,9,10,11))
        self.assertEqual(route(2,(7,8,9)),(1,2,10))
        self.assertEqual(route(2,range(1,13)),(13,14,15))
        for gear in (range(1,14),range(7,16)):
            with self.assertRaises(ValueError):
                route(2,gear)

    def test_filters(self):
        r=Reading((Offer("A",200,2),Offer("B",500,3,has_recipe=True),
                   Offer("C",400,2,has_recipe=False),Offer("D",100,2,owned=True,has_recipe=True)),600,(0,0))
        self.assertEqual(candidate(r,[True]*4),2)
        self.assertEqual(candidate(r,[True,True,False,True]),1)

    def test_stop_before_input(self):
        cancel=threading.Event()
        cancel.set()
        live=Live(None,cancel,None,.3)
        with patch.object(live,"click") as click, self.assertRaises(Stop):
            live.cycle([True]*4)
        click.assert_not_called()

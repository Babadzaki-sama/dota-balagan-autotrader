"""Release controls, with all screen capture and mouse operations disabled."""
import tkinter as tk
from tkinter import ttk
import threading
import logging
import tempfile
from pathlib import Path
from queue import Queue
import unittest
from unittest.mock import Mock, call, patch

from autotrader.app import App, SessionLog, DELAY_COLORS, OCCUPIED, PANEL, PURCHASED, precise_timer
from autotrader.play import BUTTON_HOLD, NEUTRAL, FrameNotReady, Live, NoOffer, Stop
from autotrader.inventory import slot_point
from autotrader.shop import Offer
from autotrader.vision import CENTERS, Reading
from PIL import Image


class LoggingTests(unittest.TestCase):
    def test_locked_log_keeps_records_at_rollover(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "run.log"
            log.write_text("initial" * 20, encoding="utf8")
            handler = SessionLog(log, maxBytes=100, backupCount=2, encoding="utf8")
            try:
                with patch.object(handler, "rotate", side_effect=PermissionError) as rotate:
                    for text in ("продажа", "причина остановки"):
                        handler.emit(logging.makeLogRecord(dict(msg=text)))
                    rotate.assert_called_once()
                self.assertIn("продажа\nпричина остановки",log.read_text("utf8"))
            finally:
                handler.close()


class TimerTests(unittest.TestCase):
    def test_only_finished_sale_queue_reports_elapsed_time(self):
        report = Mock()
        live = Live(None, threading.Event(), report, .11)
        with (patch.object(live, "menu") as menu,
              patch("autotrader.play.perf_counter", side_effect=[3, 4.125, 5])):
            live.sell_in_order([1, 2, 7])
            report.assert_called_with("log", "Очередь продажи • ячеек 3 • 1125 мс • задержка 110 мс")
            report.reset_mock()
            menu.side_effect = Stop("F8")
            with self.assertRaises(Stop):
                live.sell_in_order([1, 2, 7])
            self.assertFalse(any("Очередь продажи" in msg for kind, msg in
                                 (c.args for c in report.call_args_list) if kind == "log"))

    def test_timer_pairs_requests_even_on_stop(self):
        mm = Mock()
        mm.timeBeginPeriod.return_value = mm.timeEndPeriod.return_value = 0
        with patch("ctypes.WinDLL", create=True, return_value=mm):
            with precise_timer():
                mm.timeEndPeriod.assert_not_called()
            with self.assertRaisesRegex(Stop, "F8"), precise_timer():
                raise Stop("F8")
        self.assertEqual(mm.method_calls, [call.timeBeginPeriod(1), call.timeEndPeriod(1)] * 2)

    def test_timer_unavailable_keeps_worker_and_does_not_release(self):
        mm = Mock()
        mm.timeBeginPeriod.return_value = 97
        worker = Mock()
        with (patch("ctypes.WinDLL", create=True, side_effect=[OSError(), mm]),
              self.assertLogs("autotrader", level="WARNING") as log):
            for _ in range(2):
                with precise_timer():
                    worker()
        self.assertEqual(worker.call_count, 2)
        self.assertEqual(len(log.output), 2)
        mm.timeEndPeriod.assert_not_called()

    def test_early_timeout_keeps_minimum_and_remains_interruptible(self):
        stop = Mock()
        live = Live(None, stop, None, .1)
        for cancelled in (False, True):
            stop.wait.side_effect = [False, cancelled]
            with (patch("autotrader.play.perf_counter", side_effect=[0, .0495, .0505]),
                  patch.object(live, "guard") as guard):
                if cancelled:
                    with self.assertRaisesRegex(Stop, "Остановлено"):
                        live.wait(.05)
                    guard.assert_not_called()
                else:
                    live.wait(.05)
                    guard.assert_called_once()
                self.assertAlmostEqual(stop.wait.call_args.args[0], .0005)


class HotkeyTests(unittest.TestCase):
    def setUp(self):
        self.app = Mock(spec=App)
        self.app.keys = set()
        self.app.busy = False
        self.app.root = Mock()
        self.app.root.grab_current.return_value = None
        self.app.root.focus_displayof.return_value = None

    def test_shortcuts_trigger_once_per_press(self):
        for keys in ({5}, {5}, set(), {6}, {7}, {9}, {8}, {10}):
            App.hotkeys(self.app, keys, True)
        self.assertEqual(self.app.start.call_args_list, [call(False), call(True)])
        self.app.smart_buy.assert_called_once_with()
        self.app.cancel.assert_called_once_with()

    def test_stop_has_priority_and_works_in_background(self):
        App.hotkeys(self.app, {5}, False)
        self.app.busy = True
        App.hotkeys(self.app, {7, 9}, True)
        App.hotkeys(self.app, {6, 8, 9}, False)
        self.app.start.assert_not_called()
        self.app.smart_buy.assert_not_called()
        self.app.cancel.assert_called_once_with()

    def test_f6_during_auto_finishes_roll_then_repeats_passes(self):
        app=self.app
        app.busy=True
        app.auto_sweep=threading.Event()
        app.stop=threading.Event()
        app.mode=Mock()
        app.reader=None
        app.bus=Queue()
        allowed=[True,False,True,True]
        calls=[]
        def roll(mask):
            calls.append(mask)
            if len(calls)==1:
                App.hotkeys(app,{6},True)
                self.assertTrue(app.auto_sweep.is_set())
                return "Первый ролл"
            if mask[2] or len(calls)>7:
                raise NoOffer("Закреплено")
            return "Предмет"
        with patch("autotrader.app.Live") as live:
            live.return_value.cycle.side_effect=roll
            App.run(app,False,allowed,.1,0,False)
            live.assert_called_once()
        self.assertEqual(calls,[allowed]+[[j==i for j in range(4)] for i in (0,2,3)]*3)
        self.assertEqual([v for k,v in app.bus.queue if k=="done"],
                         ["Первый ролл"]+["Обновлены столбцы 1, 4"]*2)
        app.start.assert_not_called()

    def test_one_pass_visits_each_column_once(self):
        self.app.stop=threading.Event()
        self.app.bus=Queue()
        self.app.reader=None
        with patch("autotrader.app.Live") as control:
            cycle=control.return_value.cycle
            cycle.side_effect=["A",NoOffer("дорого"),"C","D"]
            App.run(self.app,True,[True]*4,None,0,False)
        self.assertEqual(cycle.call_args_list,[call([j==i for j in range(4)]) for i in range(4)])
        messages=list(self.app.bus.queue)
        self.assertEqual([v for k,v in messages if k=="done"],["Обновлены столбцы 1, 3, 4"])
        self.assertTrue(any("пропущен" in v for k,v in messages if k=="log"))

    def test_grouped_pass_once_and_after_f5(self):
        for once in (True,False):
            app=self.app
            app.auto_sweep=threading.Event()
            app.stop=threading.Event()
            app.bus=Queue()
            app.reader=None
            masks=[]
            def group(indices):
                masks.append(tuple(indices))
                if len(masks)==1:
                    return [(0,"A"),(2,"C")]
                if len(masks)==2:
                    raise NoOffer("Закреплено")
                app.stop.set()
                raise Stop("F8")
            with patch("autotrader.app.Live") as controller:
                live=controller.return_value
                live.group.side_effect=group
                def single(_):
                    app.auto_sweep.set()
                    return "D"
                live.cycle.side_effect=single
                App.run(app,once,[True,False,True,True],.125,0,False,grouped=True)
            self.assertEqual(masks,[(0,2,3),(3,)]+([] if once else [(0,2,3)]))
            self.assertEqual([v for k,v in app.bus.queue if k=="done"],
                             ([] if once else ["D"])+["Обновлены столбцы 1, 3"])

    def test_one_pass_excludes_disabled_and_stops_on_real_failure(self):
        self.app.stop=threading.Event()
        self.app.bus=Queue()
        self.app.reader=None
        with patch("autotrader.app.Live") as control:
            cycle=control.return_value.cycle
            cycle.side_effect=["A",Stop("инвентарь изменился")]
            App.run(self.app,True,[True,False,True,True],None,0,False)
        self.assertEqual(cycle.call_args_list,[call([True,False,False,False]),call([False,False,True,False])])
        self.assertFalse(any(k=="done" for k,v in self.app.bus.queue))

    def test_speed_floor(self):
        for delay,expected in [(None,.05),(.001,.05),(.15,.15)]:
            live=Live(None,threading.Event(),None,delay)
            self.assertEqual(live.delay,expected)

    def test_full_fast_pass_survives_slow_frames(self):
        from tests.test_prototype import ControlTests
        self.app.stop=threading.Event()
        self.app.bus=Queue()
        self.app.reader=None
        # Each replacement is cheaper than every untouched item.
        offers=[Offer(str(i),500+i,2,has_recipe=True) for i in range(4)]
        frames, checks, expected_clicks=[], [], []
        def frame(items,gold):
            a=ControlTests.board(items)
            for x,offer in zip(CENTERS,offers):
                if offer.name=="New":
                    a[187:236,x-35:x+35]=255
            return a,Reading(tuple(offers),gold,(0,0))
        for i,x in enumerate(CENTERS):
            start=frame([],3000)
            frames.extend([start,start])
            if i==0:
                frames.extend([start]*18)
            offers[i]=Offer(str(i),300+i,2,owned=True,owned_count=1,has_recipe=True)
            frames.extend([frame([1],2800)]*2)
            offers[i]=Offer("New",100,2,has_recipe=True)
            sales=[frame([1,2,7][j:],gold) for j,gold in enumerate((2500-i,2700-i,2900,3000))]
            if i==1:
                frames.extend([FrameNotReady("Кадр ещё не готов")]*16)
                frames.append(frame([1,2],2500-i))
            frames.extend(sales[:-1])
            frames.append(frame([],2900))  # refund panel lags behind the last sale
            frames.append(sales[-1])
            checks.append(Image.fromarray(sales[0][0]))
            expected_clicks.extend([call((x,316)),call((x,210))])
            if i==0:
                expected_clicks.extend([call(NEUTRAL)]*3)
            for slot in (1,2,7):
                expected_clicks.extend([call(slot_point(slot),right=True),call((1200+slot,970),menu_row=True)])
        with (patch.object(Live,"frame",side_effect=frames), patch.object(Live,"menu") as menu,
              patch.object(Live,"locate_menu",side_effect=lambda slot,cmd:(1200+slot,970)) as locate,
              patch.object(Live,"click") as click, patch.object(Live,"wait"),
              patch("autotrader.play.capture",side_effect=checks)):
            App.run(self.app,True,[True]*4,None,0,False)
        self.assertEqual(click.call_args_list,expected_clicks)
        self.assertEqual(menu.call_args_list,[call(1,"lock")]*4)
        self.assertEqual(locate.call_args_list,[call(1,"sell"),call(2,"sell"),call(7,"sell")])
        self.assertEqual([v for k,v in self.app.bus.queue if k=="done"],["Обновлены столбцы 1, 2, 3, 4"])

    def test_sale_queue_has_no_intermediate_frames_or_extra_clicks(self):
        from tests.test_prototype import ControlTests
        live=Live(None,threading.Event(),lambda *_:None,None)
        live.sell_targets={5:(1311,1018),6:(1377,1018),7:(1211,1018)}
        before=ControlTests.board((1,2,3,4))
        purchased=ControlTests.board(range(1,8))
        actions=[]
        def click(*args,**kw):
            actions.append("click")
        def frame():
            actions.append("frame")
            return before,Reading((),2000,(0,0))
        def capture():
            actions.append("capture")
            return Image.fromarray(purchased)
        with (patch.object(live,"click",side_effect=click),patch.object(live,"frame",side_effect=frame),
              patch("autotrader.play.capture",side_effect=capture)):
            live.sell_batch(before,purchased,[5,6,7],2000)
        self.assertEqual(actions,["capture"]+["click"]*6+["frame"])

    def test_button_released_on_stop_during_click(self):
        live=Live(None,threading.Event(),None,None)
        api=Mock()
        api.GetCursorPos.return_value=(1211,986)
        con=Mock(MOUSEEVENTF_LEFTDOWN=2,MOUSEEVENTF_LEFTUP=4)
        def wait(seconds):
            if seconds==BUTTON_HOLD:
                raise Stop("F8")
        with (patch.dict("sys.modules",{"win32api":api,"win32con":con}),
              patch.object(live,"guard",return_value=(0,0)),patch.object(live,"wait",side_effect=wait),
              self.assertRaises(Stop)):
            live.click((1211,986),menu_row=True)
        self.assertEqual(api.mouse_event.call_args_list,[call(2,0,0,0,0),call(4,0,0,0,0)])
        api.SetCursorPos.assert_called_once_with((1211,986))


class ReleaseWindowTests(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.setting=Path(folder.name)/"verify-lock.txt"
        config=patch("autotrader.app.LOCK_CHECK_FILE",self.setting)
        config.start()
        self.addCleanup(config.stop)

    def test_lock_setting_changes_only_by_user(self):
        with (patch("autotrader.app.Reader"),patch("autotrader.app.logging.getLogger"),
              patch.object(App,"log"),patch("autotrader.app.threading.Thread") as worker):
            for enabled in (False,True,False):
                try:
                    root=tk.Tk()
                except tk.TclError as exc:
                    self.skipTest(str(exc))
                root.withdraw()
                try:
                    with patch.object(root,"after"):
                        app=App(root)
                    self.assertEqual(app.lock_check.get(),enabled)
                    self.assertEqual(app.verify_lock.is_set(),enabled)
                    app.maximum.set(True)
                    app.start(True)
                    self.assertIs(worker.call_args.kwargs["args"][-1],app.verify_lock)
                    self.assertEqual(app.lock_check.get(),enabled)
                    app.lock_button.invoke()
                    self.assertEqual(app.verify_lock.is_set(),not enabled)
                    app.cancel()
                    app.set_busy(False)
                    app.maximum.set(False)
                    app.start(False)
                    app.cancel()
                    app.set_busy(False)
                    app.smart_buy()
                    self.assertTrue(worker.call_args.kwargs["kwargs"]["smart"])
                    self.assertIsNone(app.auto_sweep)
                    app.cancel()
                    self.assertEqual(app.lock_check.get(),not enabled)
                    self.assertEqual(app.verify_lock.is_set(),not enabled)
                finally:
                    root.destroy()

    def test_window_and_slot_states(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        root.withdraw()
        self.addCleanup(root.destroy)
        with (patch("autotrader.app.Reader"), patch("autotrader.app.logging.getLogger"),
              patch.object(App, "log"), patch.object(root, "after")):
            app = App(root)
        self.assertEqual(root.title(), "Бурмалган безумия • Autotrader | Release v 1.3.1")
        self.assertEqual([app.tabs.tab(i,"text") for i in range(2)],["Лавка","Дополнительные настройки"])
        advanced = root.nametowidget(app.tabs.tabs()[1])
        self.assertIs(app.lock_button.master,advanced)
        speed = next(w for w in app.widgets if w["text"] == "Макс. скорость")
        self.assertIs(speed.master.master,advanced)
        actions = next(w.master for w in app.widgets if w["text"].startswith("F7"))
        self.assertEqual([w["text"].split()[0] for w in actions.pack_slaves() if isinstance(w,tk.Button)],
                         ["F5","F6","F7","F8"])
        self.assertTrue(app.arm.get())
        self.assertFalse(app.maximum.get())
        self.assertFalse(app.precise.get())
        timer = next(w for w in app.widgets if w["text"].startswith("Точный таймер"))
        self.assertIs(timer.master, advanced)
        self.assertFalse(app.grouped.get())
        app.group_button.invoke()
        self.assertTrue(app.grouped.get())
        self.assertFalse(app.busy)
        app.allowed[0].set(False)
        app.target = 1
        app.show(Reading((Offer("Sange",2000,2,has_recipe=True,pinned=True),)*4,5000,(0,0)))
        self.assertTrue(all(card[-1]["text"]=="Закреплено" for card in app.cards))
        app.marked.add("pelt of the old wolf")
        app.show(Reading((Offer("Pelt of the Old Wolf",1700,3,has_recipe=False),)*4,5000,(0,0)))
        self.assertTrue(all(card[-1]["text"]=="Меченый • пропуск" for card in app.cards))
        app.marked.clear()
        app.target = None
        app.show(Reading((Offer("Sange",2000,2,has_recipe=True),)*4,5000,(0,0)))
        self.assertEqual(app.cards[0][-1]["text"],"Пропуск")
        self.assertEqual(app.cards[1][-1]["text"],"Выбран")
        app.allowed[0].set(True)
        app.inventory(frozenset({1, 7, 10}))
        app.slots({1, 8, 11})
        for i in (1, 7, 10):
            self.assertEqual(app.cells[i-1]["bg"], OCCUPIED)
            self.assertIn("Занято", app.cells[i-1]["text"])
        for i in (8, 11):
            self.assertEqual(app.cells[i-1]["bg"], PURCHASED)
            self.assertIn("Куплено", app.cells[i-1]["text"])
        app.slots({8})
        self.assertEqual(app.cells[10]["bg"], PANEL)
        self.assertEqual(app.cells[7]["bg"], PURCHASED)
        app.cancel()
        self.assertTrue(app.arm.get())
        self.assertTrue(app.stop.is_set())
        with patch("autotrader.app.threading.Thread") as worker:
            app.start(False)
            self.assertEqual(worker.call_args.kwargs["target"], app.run)
            self.assertEqual(str(timer["state"]), "disabled")
            self.assertEqual(worker.call_args.kwargs["args"][2:4],(.15,.5))
            self.assertTrue(worker.call_args.kwargs["kwargs"]["grouped"])
            for delay,pause in ((75,100),(100,333),(110,333),(125,500)):
                app.set_busy(False)
                for widget,value in zip(app.timings,(delay,pause)):
                    widget.current(list(map(int,widget["values"])).index(value))
                box = app.timings[0]
                if delay in (75,100):
                    color = ttk.Style(root).lookup(box["style"],"fieldbackground",box.state())
                    self.assertEqual(color,DELAY_COLORS[str(delay)])
                else:
                    self.assertEqual(str(box["style"]),"TCombobox")
                app.start(False)
                self.assertEqual(worker.call_args.kwargs["args"][2:4],(delay/1000,pause/1000))
            app.set_busy(False)
            timer.invoke()
            self.assertTrue(app.precise.get())
            app.maximum.set(True)
            app.timing_changed()
            app.start(True)
            # Stop before the worker starts. Even this exit must restore the timer.
            app.stop.set()
            mm = Mock()
            mm.timeBeginPeriod.return_value = mm.timeEndPeriod.return_value = 0
            params = worker.call_args.kwargs
            with patch("ctypes.WinDLL", create=True, return_value=mm):
                params["target"](*params["args"], **params["kwargs"])
            self.assertEqual(mm.method_calls, [call.timeBeginPeriod(1), call.timeEndPeriod(1)])
            self.assertEqual(worker.call_args.kwargs["args"][2:4],(None,0))
            self.assertFalse(worker.call_args.kwargs["kwargs"]["grouped"])
        app.set_busy(False)
        app.arm.set(False)
        app.cancel()
        self.assertFalse(app.arm.get())
        with patch("autotrader.app.threading.Thread") as worker:
            app.start(False)
            worker.assert_not_called()

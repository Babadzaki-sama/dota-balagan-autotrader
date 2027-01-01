"""Desktop interface for Бурмалган безумия."""
import os
import queue
import threading
import time
import logging
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler
import tkinter as tk
from tkinter import ttk

from autotrader import __version__
from autotrader.catalog import key
from autotrader.play import Live, NoOffer, Stop, candidate
from autotrader.screen import capture_session
from autotrader.smart import SmartBuyer
from autotrader.vision import Reader, Reading, ROOT
from autotrader.shop import Offer
from autotrader.snapshots import SweepSnapshots

BG, PANEL, TEXT, MUTED, GREEN, GOLD = "#10161e", "#1b2532", "#eef3fa", "#a7b9cb", "#63e5bd", "#ffd27a"
OCCUPIED, PURCHASED = "#762e3a", "#12583f"
PINNED = "#ccb3ff"
DELAY_COLORS = {"75":"#f3c5c5", "100":"#f6e5ac"}
LOCK_CHECK_FILE = ROOT / ".local" / "verify-lock.txt"


@contextmanager
def precise_timer():
    """Request a smaller Windows timer tick only for the lifetime of this worker."""
    import ctypes
    logger = logging.getLogger("autotrader")
    try:
        mm = ctypes.WinDLL("winmm", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        end = mm.timeEndPeriod
        active = mm.timeBeginPeriod(1) == 0
    except (AttributeError, OSError):
        active = False
    if not active:
        logger.warning("Точный таймер недоступен. Использую обычный таймер Windows")
        yield
        return
    try:
        logger.info("Точный таймер Windows включён на время работы • 1 мс")
        yield
    finally:
        try:
            released = end(1) == 0
        except OSError:
            released = False
        if not released:
            logger.warning("Windows не подтвердила отключение точного таймера")


class SessionLog(RotatingFileHandler):
    """Keep the triggering message even if Windows denies a log rename."""
    retry_at = 0

    def shouldRollover(self, record):
        return time.monotonic() >= self.retry_at and super().shouldRollover(record)

    def doRollover(self):
        try:
            super().doRollover()
        except OSError:
            # Another window may still have this log open. FileHandler.emit
            # reopens the append stream and writes the current record.
            self.retry_at = time.monotonic() + 30


class App:
    def __init__(self, root):
        self.root = root
        root.title(f"Бурмалган безумия • Autotrader | Release v {__version__}")
        root.configure(bg=BG)
        root.minsize(942, 660)
        self.bus = queue.Queue()
        self.stop = threading.Event()
        self.busy = False
        self.auto_sweep = None
        self.keys = set()
        self.reader = Reader()
        self.reading = Reading((Offer("",-1,0),)*4, None, (0,0))
        self.mode = tk.StringVar()
        self.allowed = [tk.BooleanVar(value=True) for _ in range(4)]
        self.balance = tk.StringVar(value="—")
        self.message = tk.StringVar()
        self.counter = tk.StringVar(value="Циклов: 0")
        self.rounds = 0
        self.maximum = tk.BooleanVar(value=False)
        self.precise = tk.BooleanVar(value=False)
        self.speed_status = tk.StringVar()
        self.grouped = tk.BooleanVar(value=False)
        self.verify_lock = threading.Event()
        try:
            if LOCK_CHECK_FILE.read_text(encoding="utf-8").strip() == "1":
                self.verify_lock.set()
        except OSError:
            pass
        self.lock_check = tk.BooleanVar(value=self.verify_lock.is_set())
        self.delay = tk.StringVar(value="150")
        self.pause = tk.StringVar(value="500")
        self.timings = []
        self.target = None
        self.arm = tk.BooleanVar(value=True)
        self.occupied = frozenset()
        self.purchased = frozenset()
        self.marked = set()
        self.logger = logging.getLogger("autotrader")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate=False
        if not self.logger.handlers:
            path=ROOT / ".local" / "autotrader.log"
            path.parent.mkdir(exist_ok=True)
            handler=SessionLog(path,maxBytes=500000,backupCount=2,encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            self.logger.addHandler(handler)
        self.logger.info("Autotrader %s • запуск", __version__)
        self.widgets = []
        self.cards, self.cells = [], []
        self.draw()
        self.show(self.reading)
        self.arm_changed()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(40, self.poll)

    @staticmethod
    def label(parent, text="", size=10, color=TEXT, bold=False, **kw):
        return tk.Label(parent, text=text, bg=parent["bg"], fg=color, anchor="w",
                        font=("Segoe UI",size,"bold" if bold else "normal"), **kw)

    def button(self, frame, title, command, color=PANEL, fixed=False):
        btn = tk.Button(frame, text=title, command=command, font=("Segoe UI",10,"bold"),
                        fg=TEXT if color==PANEL else BG, bg=color, activebackground=MUTED,
                        relief="flat", padx=14, pady=8, cursor="hand2")
        btn.pack(side="left",padx=(0,8))
        if not fixed:
            self.widgets.append(btn)

    def draw(self):
        body = tk.Frame(self.root,bg=BG,padx=24,pady=12)
        body.pack(fill="both",expand=True)
        def row():
            r = tk.Frame(body,bg=BG)
            r.pack(fill="x",pady=3)
            return r
        top = row()
        self.label(top,f"Бурмалган / v {__version__}",18,GREEN,True).pack(side="right")
        self.label(top,"Золото   ",11,MUTED).pack(side="left")
        self.label(top,size=18,color=GOLD,bold=True,textvariable=self.balance).pack(side="left")
        self.label(top,color=MUTED,textvariable=self.counter).pack(side="left",padx=24)
        shell = body
        style = ttk.Style(self.root)
        if "Shop.tab" not in style.element_names():
            style.element_create("Shop.tab","from","clam","Notebook.tab")
        style.configure("Shop.TNotebook",background=BG,borderwidth=0)
        style.layout("Shop.TNotebook.Tab", [
            ("Shop.tab", {"sticky":"nswe","children":[
                ("Notebook.padding", {"sticky":"nswe","children":[
                    ("Notebook.label", {"sticky":"nswe"})]})]})])
        style.configure("Shop.TNotebook.Tab",padding=(14,7),font=("Segoe UI",10,"bold"))
        style.map("Shop.TNotebook.Tab",background=[("selected",PANEL),("!selected",BG)],
                  foreground=[("selected",GREEN),("!selected",MUTED)])
        self.tabs = ttk.Notebook(shell,style="Shop.TNotebook")
        body = tk.Frame(self.tabs,bg=BG,pady=3)
        advanced = tk.Frame(self.tabs,bg=BG,padx=14,pady=16)
        self.tabs.add(body,text="Лавка")
        self.tabs.add(advanced,text="Дополнительные настройки")
        cards = row()
        for i in range(4):
            cards.columnconfigure(i,weight=1,uniform="card")
            frame = tk.Frame(cards,bg=PANEL,padx=10,pady=8,highlightthickness=1,highlightbackground=PANEL)
            frame.grid(row=0,column=i,sticky="nsew",padx=3)
            cb = tk.Checkbutton(frame,text=f"Столбец {i+1}",variable=self.allowed[i],
                command=lambda:self.show(self.reading),fg=MUTED,bg=PANEL,selectcolor=BG,
                activebackground=PANEL,activeforeground=GREEN,font=("Segoe UI",10))
            cb.pack(anchor="w")
            self.widgets.append(cb)
            labels = [self.label(frame,size=s,color=c,bold=b) for s,c,b in
                      [(11,TEXT,True),(17,GOLD,True),(9,MUTED,False),(10,GREEN,True)]]
            for w in labels:
                w.pack(fill="x",pady=2)
            self.cards.append((frame,*labels))
        status = self.label(shell,color=GREEN,size=11,bold=True,textvariable=self.message,wraplength=890)
        mid = row()
        left = tk.Frame(mid,bg=BG)
        left.pack(side="left",padx=(0,16))
        self.label(left,"Инвентарь и рюкзак",10,TEXT,True).grid(row=0,columnspan=3,sticky="w")
        self.label(left,"Тайник",10,TEXT,True).grid(row=4,columnspan=3,sticky="w",pady=(5,0))
        for i in range(15):
            w=self.label(left,str(i+1),10,MUTED,width=13,height=1)
            w.grid(row=i//3+1+(i>=9),column=i%3,padx=2,pady=2,ipady=2)
            self.cells.append(w)
        self.journal=tk.Text(mid,height=10,width=56,bg=PANEL,fg=TEXT,font=("Consolas",10),
                             state="disabled",relief="flat",wrap="word",padx=10,pady=8)
        self.journal.pack(fill="both",expand=True,pady=4)
        settings=row()
        speed_box=tk.Frame(advanced,bg=BG)
        speed_box.pack(anchor="w",pady=(0,16))
        speed=tk.Checkbutton(speed_box,text="Макс. скорость",variable=self.maximum,command=self.timing_changed,
                             bg=BG,fg=GREEN,activebackground=BG,activeforeground=GREEN,selectcolor=PANEL,
                             font=("Segoe UI",10,"bold"))
        speed.pack(anchor="w")
        self.label(speed_box,"(нестабильная работа)",8,MUTED).pack(anchor="w",padx=(4,0))
        self.widgets.append(speed)
        timer = tk.Checkbutton(advanced,text="Точный таймер Windows (1 мс)",variable=self.precise,
                               bg=BG,fg=TEXT,activebackground=BG,activeforeground=GREEN,selectcolor=PANEL,
                               font=("Segoe UI",10))
        timer.pack(anchor="w")
        self.label(advanced,"Сокращает лишнее ожидание. Если меню не успевает открыться, увеличьте задержку.",
                   10,MUTED).pack(anchor="w",padx=4,pady=(0,16))
        self.widgets.append(timer)
        for title,var,values in (("После клика, мс",self.delay,(75,100,110,125,150,200,250,350,500,750,1000)),
                                 ("Пауза, мс",self.pause,(0,100,333,500,1000,1500,2000,3000,5000))):
            self.label(settings,title,10,MUTED).pack(side="left",padx=6)
            w=ttk.Combobox(settings,textvariable=var,values=values,state="readonly",width=6)
            w.pack(side="left",padx=4)
            self.timings.append(w)
        self.style_delay(self.timings[0])
        self.group_button=tk.Checkbutton(settings,text="F6 • групповой выкуп",variable=self.grouped,
                            bg=BG,fg=TEXT,activebackground=BG,activeforeground=GREEN,
                            selectcolor=PANEL,font=("Segoe UI",10))
        self.group_button.pack(side="right")
        self.timing_changed()
        options=row()
        self.lock_button=tk.Checkbutton(advanced,text="Проверять отключение сборки (175 мс)",
                           variable=self.lock_check,command=self.lock_check_changed,
                           bg=BG,fg=TEXT,activebackground=BG,activeforeground=GREEN,selectcolor=PANEL,
                           font=("Segoe UI",10))
        self.lock_button.pack(anchor="w")
        self.label(advanced,"В F7 обязательные замки проверяются всегда.",10,MUTED).pack(anchor="w",padx=4)
        self.label(options,size=10,color=GOLD,textvariable=self.speed_status).pack(side="left")
        arm=tk.Checkbutton(options,text="Управлять мышью в Dota 2",variable=self.arm,command=self.arm_changed,
                           bg=BG,fg=GOLD,activebackground=BG,activeforeground=GOLD,selectcolor=PANEL,
                           font=("Segoe UI",11,"bold"))
        arm.pack(side="right")
        self.widgets.append(arm)
        self.label(body,"1920 × 1080 • Вещи можно разложить в любом порядке. Отключите сборку у своих компонентов "
                   "и не перемещайте их во время работы.",9,MUTED,wraplength=880).pack(anchor="w",pady=4)
        body = shell
        actions=row()
        actions.pack_configure(side="bottom")
        status.pack(side="bottom",fill="x",pady=5)
        self.tabs.pack(fill="both",expand=True,pady=(4,0))
        self.button(actions,"F5   Крутить бурмалду",lambda:self.start(False),GREEN)
        self.button(actions,"F6   Один цикл",lambda:self.start(True))
        self.button(actions,"F7   Умная скупка",self.smart_buy)
        self.button(actions,"F8   Стоп",self.cancel,"#ff9886",True)
        self.label(actions,size=11,color=GOLD,textvariable=self.mode).pack(side="right")

    def style_delay(self, box):
        # The native Windows combobox ignores fieldbackground in readonly mode.
        style = ttk.Style(self.root)
        if "Delay.field" not in style.element_names():
            style.element_create("Delay.field","from","clam","Combobox.field")
            style.element_create("Delay.downarrow","from","clam","Combobox.downarrow")
        style.layout("Delay.TCombobox",[
            ("Delay.downarrow",{"side":"right","sticky":"ns"}),
            ("Delay.field",{"sticky":"nswe","children":[
                ("Combobox.padding",{"sticky":"nswe","children":[
                    ("Combobox.textarea",{"sticky":"nswe"})]})]})])
        def update(*_):
            color = DELAY_COLORS.get(self.delay.get())
            if color:
                style.map("Delay.TCombobox",fieldbackground=[("!disabled",color)],
                          selectbackground=[("!disabled",color)],foreground=[("!disabled",BG)],
                          selectforeground=[("!disabled",BG)])
            box.configure(style="Delay.TCombobox" if color else "TCombobox")
        def tint_rows():
            # Tk populates the popup list after postcommand returns.
            popup = box.tk.call("ttk::combobox::PopdownWindow",box)
            for index,value in enumerate(box["values"]):
                color = DELAY_COLORS.get(str(value))
                if color:
                    box.tk.call(f"{popup}.f.l","itemconfigure",index,"-background",color,
                                "-foreground",BG,"-selectbackground",color,"-selectforeground",BG)
        box.configure(postcommand=lambda:box.after_idle(tint_rows))
        self.delay.trace_add("write",update)
        update()

    def lock_check_changed(self):
        # The worker consults this event without calling Tk from its thread.
        enabled = self.lock_check.get()
        if enabled:
            self.verify_lock.set()
        else:
            self.verify_lock.clear()
        try:
            LOCK_CHECK_FILE.parent.mkdir(parents=True,exist_ok=True)
            LOCK_CHECK_FILE.write_text("1" if enabled else "0",encoding="utf-8")
        except OSError:
            self.log("Настройка проверки сборки сохранена только до закрытия окна")

    def timing_changed(self):
        self.speed_status.set("Макс. скорость включена" if self.maximum.get() else "")
        self.group_button.config(state="disabled" if self.busy or self.maximum.get() else "normal")
        for w in self.timings:
            w.config(state="disabled" if self.busy or self.maximum.get() else "readonly")

    def arm_changed(self):
        if self.arm.get():
            self.mode.set("Игра • мышь включена")
            self.message.set("F5 — крутить, F6 — пройти столбцы 1–4, F7 — умная скупка, F8 — стоп.")
            self.log("F5, F6 и F7 отправляют реальные клики. Возможна потеря золота.")
        else:
            self.mode.set("Просмотр")
            self.message.set("Для покупки по F5, F6 или F7 включите управление мышью.")

    def log(self,text):
        self.logger.info(text)
        self.journal.config(state="normal")
        self.journal.insert("end",time.strftime("%H:%M:%S  ")+text+"\n")
        if int(self.journal.index("end").split(".")[0]) > 300:
            self.journal.delete("1.0","51.0")
        self.journal.see("end")
        self.journal.config(state="disabled")

    def show(self,reading):
        self.reading=reading
        gold=reading.gold
        self.balance.set("—" if gold is None else f"{gold:,}".replace(","," "))
        selected = self.target if self.target is not None else candidate(
            reading,[v.get() and key(o.name) not in self.marked
                     for v,o in zip(self.allowed,reading.offers)],self.occupied)
        for i,(offer,card) in enumerate(zip(reading.offers,self.cards)):
            frame,title,price,info,state=card
            title.config(text=offer.name or "Не опознано")
            price.config(text="—" if offer.price<0 else f"{offer.price:,}".replace(","," "))
            desc={True:"со свитком",False:"свиток отдельно",None:"неизвестно"}[offer.has_recipe]
            if offer.recipe_owned:
                desc="свой свиток"
            info.config(text=f"Части: {offer.parts or '—'}  ·  {desc}")
            if offer.is_shard:
                info.config(text="Только тайник • нужно 9/9")
            if key(offer.name) in self.marked and offer.pinned is not True:
                frame.config(highlightbackground=PINNED)
                state.config(text="Меченый • пропуск",fg=PINNED)
                continue
            if offer.pin_status:
                color = PINNED if offer.pinned else GOLD
                frame.config(highlightbackground=color)
                state.config(text=offer.pin_status,fg=color)
                continue
            frame.config(highlightbackground=GREEN if selected==i else PANEL)
            reason=offer.reason(gold) if gold is not None else "Нет баланса"
            if offer.is_shard and reason == "Доступен":
                occupied = self.occupied | self.purchased
                if not set(range(1,10)) <= occupied:
                    reason="Нужны занятые 1–9"
                elif len(occupied) == 15:
                    reason="Тайник заполнен"
            if offer.owned_count:
                reason=f"Уже есть частей: {offer.owned_count}"
            if not self.allowed[i].get():
                reason="Пропуск"
            state.config(text="Выбран" if selected==i else reason,fg=GREEN if selected==i else MUTED)

    def slots(self,purchased=()):
        self.purchased = frozenset(purchased)
        for i,w in enumerate(self.cells,1):
            if i in self.occupied:
                label,bg,fg="Занято",OCCUPIED,"#ffe7ea"
            elif i in purchased:
                label,bg,fg="Куплено",PURCHASED,"#daffeb"
            else:
                label,bg,fg="",PANEL,MUTED
            w.config(text=f" {i}  {label}",bg=bg,fg=fg)

    def inventory(self,occupied):
        self.occupied=occupied
        self.slots()
        self.show(self.reading)

    def set_busy(self,busy):
        self.busy=busy
        if not busy:
            self.auto_sweep = None
        for w in self.widgets:
            w.config(state="disabled" if busy else "normal")
        self.timing_changed()

    def smart_buy(self):
        self.start(False, smart=True)

    def start(self,once,*,smart=False):
        if self.busy:
            return
        if not self.arm.get():
            self.message.set("Для запуска включите управление мышью в Dota 2")
            return
        self.stop.clear()
        self.marked.clear()
        self.set_busy(True)
        self.auto_sweep = None if once or smart else threading.Event()
        if smart:
            self.mode.set("F7 • Умная скупка")
        delay,pause=(None,0) if self.maximum.get() else (int(self.delay.get())/1000,int(self.pause.get())/1000)
        args=(once,[v.get() for v in self.allowed],delay,pause,bool(self.root.focus_displayof()),self.verify_lock)
        worker = precise_timer()(self.run) if self.precise.get() else self.run
        threading.Thread(target=worker,args=args,kwargs={"grouped":self.grouped.get() and delay is not None, "smart":smart},
                         daemon=True).start()

    @capture_session()
    def run(self,once,allowed,delay,pause,countdown,verify_lock=None,*,grouped=False,smart=False):
        def report(kind,value):
            self.bus.put((kind,value))
        snapshots = None
        try:
            if not any(allowed):
                raise Stop("Выберите хотя бы один столбец")
            controller = SmartBuyer if smart else Live
            control=controller(self.reader,self.stop,report,delay,verify_lock=verify_lock)
            if countdown:
                for seconds in (3,2,1):
                    report("log",f"Перейдите в Dota 2. До запуска {seconds} с. F8 — отмена.")
                    if self.stop.wait(1):
                        raise Stop("Запуск отменён")
            if smart:
                control.run_smart(allowed,pause)
                return
            # Read the mode only between complete rolls, keeping the inventory baseline.
            while not once and not self.stop.is_set() and not self.auto_sweep.is_set():
                report("done",control.cycle(allowed))
                if self.stop.wait(pause):
                    return
            columns=[i for i,enabled in enumerate(allowed) if enabled]
            label = "Один цикл" if once else "Автопроход"
            while not self.stop.is_set():
                completed=[]
                remaining=columns.copy()
                while remaining:
                    i=remaining[0]
                    if self.stop.is_set():
                        return
                    report("target",i)
                    report("log",f"{label} • столбец {i+1} из 4")
                    try:
                        if grouped:
                            results=control.group(remaining)
                        else:
                            results=[(i,control.cycle([j==i for j in range(4)]))]
                    except NoOffer as exc:
                        report("log",f"Столбец {i+1} пропущен • {exc}")
                        remaining.pop(0)
                        continue
                    for index,name in results:
                        completed.append(str(index+1))
                        report("log",f"Столбец {index+1} обновлён • {name}")
                    del remaining[:len(results)]
                    if (not once or remaining) and self.stop.wait(pause):
                        return
                if not completed:
                    report("log","Проход завершён. Нет доступных столбцов")
                    return
                report("done","Обновлены столбцы " + ", ".join(completed))
                if once:
                    return
                if snapshots is None:
                    snapshots = SweepSnapshots(report)
                control.on_next_shop = snapshots.enqueue
        except Exception as exc:
            report("log",str(exc) or type(exc).__name__)
        finally:
            if snapshots is not None:
                snapshots.close()
            report("end",None)

    def cancel(self):
        self.stop.set()
        self.message.set("Стоп • проверьте инвентарь")

    def hotkeys(self,down,game):
        new=down-self.keys
        self.keys=down
        if 8 in new:
            self.cancel()
        elif new and not self.root.grab_current() and (game or self.root.focus_displayof()):
            if self.busy:
                if (6 in new and self.auto_sweep is not None
                        and not self.auto_sweep.is_set() and not self.stop.is_set()):
                    self.auto_sweep.set()
                    self.mode.set("Авто • по столбцам 1–4")
                    self.log("F6 • автопроходы, один снимок за проход в .dev/augment_log")
            elif 7 in new:
                self.smart_buy()
            elif 5 in new or 6 in new:
                self.start(6 in new)

    def poll(self):
        if os.name=="nt":
            import win32api, win32gui
            down={n for n in range(5,9) if win32api.GetAsyncKeyState(111+n)&0x8000}
            game=win32gui.GetForegroundWindow()==win32gui.FindWindow("SDL_app","Dota 2")!=0
            self.hotkeys(down,game)
        while not self.bus.empty():
            kind,value=self.bus.get()
            if kind=="scan":
                self.show(value)
                self.logger.info("Баланс %s | %s",value.gold," | ".join(
                    f"{o.name or '?'} {o.price}" for o in value.offers))
            elif kind=="inventory":
                self.inventory(value)
            elif kind=="purchased":
                self.slots(value)
            elif kind=="marked":
                self.marked.add(value)
                self.show(self.reading)
            elif kind=="target":
                self.target=value
                self.show(self.reading)
            elif kind=="end":
                self.set_busy(False)
                self.target=None
                self.show(self.reading)
                self.mode.set("Игра • мышь включена" if self.arm.get() else "Просмотр")
            elif kind=="done":
                self.rounds+=1
                self.counter.set(f"Циклов: {self.rounds}")
                self.message.set(f"{value} • цикл завершён")
                self.log(self.message.get())
            else:
                self.message.set(value)
                self.log(value)
        self.root.after(40,self.poll)

    def close(self):
        self.stop.set()
        self.root.destroy()


def main():
    if os.name=="nt":
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    App(tk.Tk()).root.mainloop()

"""Foreground-only mouse controller. F5 repeats, F6 sweeps, F7 accumulates, F8 stops."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from .catalog import key, recipes
from .inventory import CENTERS as SLOTS, STASH, purchase_slots, sale_order, sell_point, slot_point
from .menu import MenuFrame, menu_box, menu_highlighted, menu_target
from .shop import choose
from .screen import CLIENT_SIZE, grab
from .vision import CENTERS, HUD, gold_mask, icon, pixels, runs, matching_scroll, shard_price


class Stop(RuntimeError):
    pass


class FrameNotReady(Stop):
    """A transient HUD state. Only the screenshot may be retried."""


class UnstableInventory(FrameNotReady):
    """A protected icon may be obscured. Never accept a new baseline."""


class InventoryHidden(FrameNotReady):
    """A tooltip or menu may temporarily cover the HUD frame."""


class NoOffer(Stop):
    """No purchase started. A single pass may continue to the next column."""


MIN_CLICK_DELAY = .05
LOCK_CHECK_DELAY = .175
BUTTON_HOLD = .025
NEUTRAL = (1410,760)
CURSOR_TOLERANCE = 2


def check_cursor(dest, *, after=False):
    import win32api as api
    x, y = api.GetCursorPos()
    dx, dy = x - dest[0], y - dest[1]
    if max(abs(dx), abs(dy)) > CURSOR_TOLERANCE:
        stage = " после клика" if after else ""
        raise Stop(f"Курсор сместился{stage} на ({dx}, {dy}) пикс.")


def candidate(reading, allowed, occupied=()):
    if reading.gold is None:
        return None
    options = []
    for o, enabled in zip(reading.offers, allowed):
        usable = o.enabled and enabled and (o.has_recipe is not None or o.is_shard)
        if o.is_shard and (o.owned or o.recipe_owned):
            usable = False
        if o.owned != bool(o.owned_count) or o.owned_count + int(o.recipe_owned) > len(occupied):
            usable = False
        try:
            purchase_slots(o, occupied)
        except ValueError:
            usable = False
        # The displayed total already excludes owned parts.
        options.append(replace(o, enabled=usable, owned=False))
    return choose(options, reading.gold)


def component_names(item):
    variants = recipes(item.name)
    return {key(p) for variant in variants for p in variant["parts"]}


def group_plan(reading, indices, protected):
    """Longest consecutive eligible prefix. Reserve full prices and slots before sharing."""
    group,used,names,parts = [],set(protected),set(),set()
    remaining = reading.gold
    for i in indices:
        item = reading.offers[i]
        name = key(item.name)
        components = component_names(item)
        if (not components or name in names or name in parts or names & components
                or item.parts < 2 or item.recipe_owned or item.owned_count >= item.parts
                or item.price >= remaining or candidate(reading,[j==i for j in range(4)],protected) != i):
            break
        try:
            slots = purchase_slots(item,used)
        except ValueError:
            break
        group.append(i)
        names.add(name)
        parts.update(components)
        used.update(slots)
        remaining -= item.price
    return tuple(group)


def matches_repricing(before, after, index, spent):
    """A changed neighbour can explain a proportional shift, not an arbitrary debit."""
    price = before.offers[index].price
    delta = spent - price
    for j,(old,new) in enumerate(zip(before.offers,after.offers)):
        if (j == index or not old.name or old.name != new.name
                or old.owned_count != new.owned_count or min(old.price,new.price) <= 0):
            continue
        shift = new.price - old.price
        # Only part of the item may have been repriced. Allow one gold for rounding.
        if shift*delta > 0 and abs(delta) <= price * abs(shift) / old.price + 1:
            return True
    return False


def window():
    import win32gui as gui
    h = gui.FindWindow("SDL_app", "Dota 2")
    if not h or gui.GetForegroundWindow() != h or gui.IsIconic(h):
        raise Stop("Dota 2 должна быть на переднем плане")
    if gui.GetClientRect(h)[2:] != CLIENT_SIZE:
        raise Stop("Для управления нужно окно игры 1920 × 1080")
    return gui.ClientToScreen(h, (0, 0))


def capture(box=None):
    x, y = window()
    left,top,right,bottom = box or (0,0,*CLIENT_SIZE)
    if not (0 <= left < right <= CLIENT_SIZE[0] and 0 <= top < bottom <= CLIENT_SIZE[1]):
        raise Stop("Область захвата выходит за пределы окна Dota 2")
    frame = grab((x+left, y+top, x+right, y+bottom))
    if window() != (x,y) or frame.size != (right-left,bottom-top):
        raise Stop("Положение окна изменилось")
    return frame


MENU = {"lock": "Отключить сборку", "unlock": "Включить сборку", "sell": "Продать"}


def free_recipe(a, cx, reader, *, origin=(0,0)):
    # Only accept a single coin/zero pair beside a visible parchment icon.
    # The gold ink on the scroll itself can be mistaken for extra digits.
    # Restrict OCR to the price on the right, verify parchment separately.
    left,top = origin
    cx -= left
    start = 330-top
    strip = a[start:start+510, cx+3:cx+66]
    m = gold_mask(strip)
    if len(m) < 18 or m.shape[1] < 6:
        return None
    # The zero must start at cx+8..cx+18 (columns 5..15 of the strip).
    # Check that prefix for all 16px windows at once, keeping the same
    # two-pixel step and bottom margin. A blank prefix has argmax zero.
    windows = np.lib.stride_tricks.sliding_window_view(m[:, :16], 16, axis=0)[:-2:2]
    first = windows.any(axis=2).argmax(axis=1)
    for y in (2 * np.flatnonzero(first >= 5)).tolist():
        row = m[y:y+16]
        spans = runs(row)
        if len(spans) != 2 or reader.number(row) != 0:
            continue
        x = int(cx+3+spans[0,0])
        if not 8 <= x-cx <= 18:
            continue
        parchment = a[start+y-4:start+y+21, x-52:x-9].astype(int)
        r,g,b = parchment.transpose(2,0,1)
        if ((r>95)&(r>g+15)&(g>b+15)).sum() > 140:
            zero = row[:,spans[0,0]:spans[0,1]]
            lines = np.flatnonzero(zero.any(1))
            return left+x-35, 330+y+int((lines[0]+lines[-1]+1)//2)
    return None


def inventory_offset(a):
    # The hero's ability panel moves the inventory. Locate its gold top-right corner.
    band = a[935:944,1210:1411].astype("i2")
    if band.shape != (9,201,3):
        raise Stop("Инвентарь обрезан")
    vertical = band.mean((0,2))
    edge = (vertical[:-1] > 108) & (vertical[1:] < 70)
    # A desaturated border must still have two full-height bright pixels,
    # a dark exterior and a warm tint across the entire vertical stroke.
    gold = band[0,:-1,0] - band[0,:-1,2] > 30
    warm = (band[:,:-1,0] - band[:,:-1,2]).mean(0) > 8
    stroke = (band.mean(2).min(0) > 105)
    edge &= gold | (warm & stroke[:-1] & np.r_[False,stroke[:-2]] & (vertical[1:] < 25))
    found = [int(x)+1210 for x in np.flatnonzero(edge)
             if x >= 12 and band[0,x-12:x+1].mean() > 100 and band[1:,x-2].mean() < 55]
    if len(found) != 1:
        raise InventoryHidden("Не найдена рамка инвентаря. Закройте меню и подсказки")
    return found[0]-1303


def slot_image(a, slot, dx=0):
    x,y = SLOTS[slot]
    x += dx
    return a[y-12:y+12, x-22:x+22].astype('i2')


def empty_slot(a, i, dx):
    v = slot_image(a,i,dx)
    thumb = np.asarray(Image.fromarray(v.astype("uint8")).resize((11,6)))
    if np.abs(thumb - np.array(HUD["empty"][i-1])).mean() > 9:
        return False
    if i <= 6:
        return 42 < v.mean() < 100 and v.std() < 23 and np.ptp(v,axis=2).mean() < 20
    return v.mean() <= 25 and v.std() <= 15


def empty_inventory(a):
    try:
        dx = inventory_offset(a)
    except Stop:
        return False
    return all(empty_slot(a,i,dx) for i in SLOTS)


def stash_image(a, i):
    x = STASH[i]
    return a[908:932,x-16:x+16].astype("i2")


def occupied_slots(a, dx=None):
    if dx is None:
        dx = inventory_offset(a)
    occupied = {i for i in SLOTS if not empty_slot(a,i,dx)}
    for i in STASH:
        v = stash_image(a,i)
        if not (24 < v.mean() < 47 and v.std() < 10):
            occupied.add(i)
    return frozenset(occupied)


def personal_slots(a, dx=None):
    return occupied_slots(a, dx)


def personal_recipes(a, reading, occupied):
    if not occupied or not reading.recipe_icons:
        return reading
    dx = inventory_offset(a)
    offers = list(reading.offers)
    for index,patch in enumerate(reading.recipe_icons):
        if patch is not None and matching_scroll(a,patch,occupied,dx) is not None:
            offers[index] = replace(offers[index],recipe_owned=True)
    return replace(reading,offers=tuple(offers))


def _added_lock(old, new, stash):
    """Accept only a new white padlock on an otherwise unchanged icon."""
    left = 16 if stash else 22
    body = np.s_[:19, left:left+14]
    white = new[body].min(2) > 170
    rows = np.flatnonzero(white.sum(1) >= 10)
    if len(rows) < 5 or rows[-1]-rows[0] > 11:
        return False
    if (white & (old[body].min(2) < 150)).sum() < 40:
        return False
    # Include the shackle and antialiasing. Compare the rest at the original
    # threshold, so an unrelated replacement is still reported.
    visible = np.ones(old.shape[:2], dtype=bool)
    visible[max(0,rows[0]-9):rows[-1]+3, left-2:left+16] = False
    return np.abs(new[visible]-old[visible]).mean() <= (13 if stash else 19)


def changed_slots(before, after, *, confirmed_locks=(), after_dx=None, slots=None):
    dx = inventory_offset(before)
    if after_dx is None:
        after_dx = inventory_offset(after)
    if after_dx != dx:
        raise Stop("Положение инвентаря изменилось")
    main = SLOTS if slots is None else SLOTS.keys() & slots
    stash = STASH if slots is None else STASH.keys() & slots
    changed = {i for i in main if np.abs(slot_image(before,i,dx)-slot_image(after,i,dx)).mean() > 19}
    changed.update(i for i in stash if np.abs(stash_image(before,i)-stash_image(after,i)).mean() > 13)
    for i in changed.intersection(confirmed_locks):
        old, new = ((stash_image(before,i), stash_image(after,i)) if i in STASH
                    else (slot_image(before,i,dx), slot_image(after,i,dx)))
        if _added_lock(old, new, i in STASH):
            changed.remove(i)
    return changed


def new_slots(initial, current, protected, *, confirmed_locks=(), known_scrolls=()):
    """Only a transition from an empty to a filled cell can authorize a sale."""
    dx = inventory_offset(current)
    occupied = occupied_slots(current, dx)
    changed = changed_slots(initial,current,confirmed_locks=confirmed_locks,after_dx=dx)
    if not protected <= occupied:
        raise Stop(f"Освободились защищённые ячейки {sorted(protected-occupied)}. Продажа отменена")
    # A paid F7 recipe can first become visible after its total reaches zero.
    # Its slot must still be occupied before a sale. Never exempt personal items.
    changed.difference_update(protected.intersection(known_scrolls))
    if changed & protected:
        raise UnstableInventory(f"Изменились личные ячейки {sorted(changed & protected)}. Продажа отменена")
    added = occupied - protected
    if changed != added:
        raise FrameNotReady("Жду устойчивые иконки новых предметов")
    return added


def has_gaps(occupied):
    for group in (range(1,7),range(7,10),range(10,16)):
        if any(i in occupied and i-1 not in occupied for i in group[1:]):
            return True
    return False


class Live:
    scroll_attempts = 1
    scroll_threshold = 846
    recipe_bottom = 846
    confirm_recipe = False

    def __init__(self, reader, cancelled, report, delay, *, verify_lock=None):
        self.reader, self.cancelled, self.report = reader, cancelled, report
        self.verify_lock = verify_lock
        self.maximum = delay is None
        self.delay = MIN_CLICK_DELAY if self.maximum else max(MIN_CLICK_DELAY,delay)
        self.last_reading = None
        self.anchor = None
        self.baseline = None
        self.baseline_slots = None
        self.previous_gold = None
        self.dx = 0
        self.sell_targets = {}
        self.park_from = None
        self.on_next_shop = None

    def guard(self):
        if self.cancelled.is_set():
            raise Stop("Остановлено. Проверьте инвентарь перед перезапуском.")
        pos = window()
        if self.anchor is None:
            self.anchor = pos
        if self.anchor != pos:
            raise Stop("Окно переместилось")
        return pos

    def wait(self, seconds):
        # A Windows timeout can expire just before the requested interval.
        # Keep the click delay a minimum, including when using a 1 ms tick.
        deadline = perf_counter() + seconds
        while seconds > 0:
            if self.cancelled.wait(seconds):
                raise Stop("Остановлено игроком")
            seconds = deadline - perf_counter()
        self.guard()

    def move_to(self,point):
        import win32api as api
        x,y = self.guard()
        dest = x+point[0], y+point[1]
        try:
            api.SetCursorPos(dest)
        except api.error as exc:
            raise Stop(f"Windows не разрешила перемещение курсора. Клик отменён ({exc.winerror}).") from exc
        return dest

    def click(self, point, right=False, wheel=False, *, menu_row=False, right_delay=MIN_CLICK_DELAY):
        import win32api as api
        import win32con as con
        self.park_from = None
        dest = self.move_to(point)
        self.wait(MIN_CLICK_DELAY if menu_row or wheel else (.02 if self.maximum else .045))
        check_cursor(dest)
        if wheel:
            api.mouse_event(con.MOUSEEVENTF_WHEEL,0,0,-360,0)
        else:
            down,up = ((con.MOUSEEVENTF_RIGHTDOWN,con.MOUSEEVENTF_RIGHTUP) if right
                       else (con.MOUSEEVENTF_LEFTDOWN,con.MOUSEEVENTF_LEFTUP))
            api.mouse_event(down,0,0,0,0)
            try:
                self.wait(BUTTON_HOLD)
            finally:
                # F8 or loss of focus must never leave a mouse button held down.
                api.mouse_event(up,0,0,0,0)
        self.wait(right_delay if right else MIN_CLICK_DELAY)
        if not right and point != NEUTRAL:
            check_cursor(dest, after=True)
            if menu_row:
                self.park_from = dest
            else:
                self.move_to(NEUTRAL)
        if not right and self.delay > MIN_CLICK_DELAY:
            self.wait(self.delay-MIN_CLICK_DELAY)

    def frame(self):
        self.guard()
        a = pixels(capture())
        try:
            reading = self.reader.read(a)
        except ValueError as exc:
            raise FrameNotReady(f"Лавка не читается • {exc}") from exc
        if any(patch is not None for patch in reading.recipe_icons):
            protected = self.baseline_slots if self.baseline is not None else personal_slots(a)
            reading = personal_recipes(a,reading,protected)
        if reading != self.last_reading:
            self.report("scan",reading)
            self.last_reading=reading
        hud = self.reader.number(gold_mask(a[1030:1059,1760:1918]),True)
        if reading.gold is None or reading.gold != hud:
            raise FrameNotReady("Баланс не подтверждён на двух панелях")
        return a, reading

    def locate_menu(self, slot, command):
        x,y = slot_point(slot,self.dx)
        checking = command == "unlock"
        box = menu_box(slot,self.dx)
        if checking:
            self.click((x,y), right=True, right_delay=LOCK_CHECK_DELAY)
        else:
            self.click((x,y), right=True)
        previous = None
        attempts = 0
        def read():
            nonlocal previous, attempts
            image = capture(box)
            a = pixels(image)
            menu = MenuFrame(a, slot, self.dx, cropped=True)
            target = menu.target(command)
            if checking and target:
                # Seeing “Enable combining” confirms the lock. Never click it.
                return target
            if target and target != previous:
                self.move_to(target)
            if target and target == previous:
                local = (target[0]-box[0], target[1]-box[1])
                if menu_highlighted(a,local):
                    if self.maximum:
                        sell = target if command=="sell" else menu.target("sell")
                        if sell:
                            self.sell_targets[slot] = sell
                    return target
            previous = target
            attempts += 1
            if attempts == 12:
                self.save_menu(image)
            raise FrameNotReady(f"Жду команду «{MENU[command]}»")

        target = self.read_when_ready(f"Ячейка {slot}",(),read,
                                      retry_delay=LOCK_CHECK_DELAY if checking else None)
        self.report("log",f"Ячейка {slot} • найдено «{MENU[command]}»")
        return target

    def menu(self, slot, command):
        if command == "sell" and not self.maximum:
            self.click(slot_point(slot,self.dx),right=True)
            # click() already waited MIN_CLICK_DELAY after releasing the button.
            if self.delay > MIN_CLICK_DELAY:
                self.wait(self.delay-MIN_CLICK_DELAY)
            self.click(sell_point(slot,self.dx),menu_row=True)
            return
        target = self.locate_menu(slot,command)
        if command == "unlock":
            self.click(NEUTRAL)
        else:
            self.click(target,menu_row=True)

    def save_menu(self,image):
        path = Path(__file__).resolve().parents[1] / ".local" / "last-menu.png"
        try:
            path.parent.mkdir(exist_ok=True)
            image.save(path)
            self.report("log","Снимок области меню сохранён в .local/last-menu.png")
        except OSError:
            self.report("log","Не удалось сохранить снимок меню")

    def read_when_ready(self, label, slots, read, *, retry_delay=None):
        """Only retry a read, never a purchase, sale or scroll click."""
        attempt = 0
        unstable = 0
        while True:
            try:
                return read()
            except FrameNotReady as exc:
                attempt += 1
                if isinstance(exc, UnstableInventory):
                    unstable += 1
                    if unstable >= 3:
                        raise Stop(str(exc)) from exc
                if self.park_from is not None:
                    check_cursor(self.park_from, after=True)
                    self.move_to(NEUTRAL)
                    self.park_from = None
                elif isinstance(exc, InventoryHidden) and self.baseline is None and attempt == 1:
                    # Clear an initial hover without clicking or repositioning on every retry.
                    self.move_to(NEUTRAL)
                if attempt == 5:
                    info = f" • ячейки {sorted(slots)}" if slots else ""
                    self.report("log", f"{label} • {exc}{info}. Проверяю следующий кадр. F8 — стоп.")
                # Keep fast frames fast. Back off on long waits; F8 interrupts Event.wait.
                self.wait(retry_delay if retry_delay is not None else
                          .2 if attempt > 12 else (.02 if self.maximum else .05))

    def scroll_to_recipe(self, x, item, find, already_rolled):
        """Retry wheel input only. No mouse actions inside a retried observation."""
        for attempt in range(1, self.scroll_attempts + 1):
            if already_rolled and already_rolled():
                return None
            self.report("log", f"{item.name} • прокрутка вниз {attempt}/{self.scroll_attempts}")
            self.click((x,680), wheel=True)
            previous = None
            misses = 0
            more = attempt < self.scroll_attempts
            # A short list may already be at its end. Accept only a fully
            # visible, stationary icon after exhausting the wheel attempts.
            limit = self.scroll_threshold if more else self.recipe_bottom

            def settled():
                nonlocal previous, misses
                last, previous = previous, find()
                if previous is None or previous[1] >= limit:
                    misses += 1
                    if misses % 4 == 0 and (more or (already_rolled and already_rolled())):
                        return None
                elif previous == last:
                    return previous
                else:
                    misses = 0
                raise FrameNotReady("Жду бесплатный свиток после прокрутки")

            point = self.read_when_ready(item.name, (), settled)
            if point is not None:
                # A late refresh can put another free scroll in this column.
                return None if already_rolled and already_rolled() else point
        return None

    def buy_scroll(self, x, item, *, already_rolled=None):
        # Only the icon and zero-price strip fit in this crop.
        box = (x-48,326,x+66,846)
        strip = None
        def find():
            nonlocal strip
            strip = pixels(capture(box))
            return free_recipe(strip,x,self.reader,origin=box[:2])

        point = find()
        if point is None:
            self.wait(.05)
            point = find()
        if point is not None and self.confirm_recipe and point[1] < self.scroll_threshold:
            self.wait(.05)
            if find() != point:
                point = None
        if point is None or point[1] >= self.scroll_threshold:
            point = self.scroll_to_recipe(x, item, find, already_rolled)
            if point is None:
                self.report("log", f"{item.name} • столбец уже сменился, свиток не покупаю")
                return
        self.report("log",f"Свиток за 0 • клик по иконке {point}")
        self.click(point)
        # Keep the exact parchment before it is dimmed or the shop redraws.
        cx, cy = point[0]-box[0], point[1]-box[1]
        if cx >= 25 and cy >= 18 and cx+25 <= strip.shape[1] and cy+18 <= strip.shape[0]:
            return strip[cy-18:cy+18,cx-25:cx+25].copy()

    def sell_in_order(self, order, *, retained=()):
        protected = set(self.baseline_slots or ()) | set(retained)
        if not order or len(set(order)) != len(order) or set(order).intersection(protected):
            raise Stop("Некорректная очередь продажи или пересечение с личными вещами")
        pending = set(order) | set(retained)
        self.report("purchased",frozenset(pending))
        started = perf_counter()
        for slot in order:
            self.report("log", f"Продажа из ячейки {slot}")
            self.menu(slot,"sell")
            pending.remove(slot)
            self.report("purchased",frozenset(pending))
        elapsed = (perf_counter() - started) * 1000
        self.report("log", f"Очередь продажи • ячеек {len(order)} • {elapsed:.0f} мс • задержка {self.delay*1000:.0f} мс")

    def inventory_frame(self, initial):
        # Only the bottom HUD. Keep full-frame coordinates for the shared detectors.
        h,w = initial.shape[:2]
        a = np.zeros_like(initial)
        a[895:,1040:] = pixels(capture((1040,895,w,h)))
        return a

    def inventory_delta(self, initial, protected, *, confirmed_locks=()):
        return new_slots(initial,self.inventory_frame(initial),protected,confirmed_locks=confirmed_locks)

    def verify_new(self, initial, protected, expected, *, optional_scroll=None, rolled=None, confirmed_locks=()):
        """Confirm once before selling. Never retry a click or sell an inferred empty slot."""
        def read():
            actual = self.inventory_delta(initial,protected,confirmed_locks=confirmed_locks)
            if actual - expected:
                raise Stop(f"Покупка вне расчётных ячеек {sorted(actual-expected)}")
            if actual == expected:
                return actual
            if (optional_scroll is not None and actual and actual == expected-{optional_scroll}
                    and rolled and rolled()):
                # Wait out a possible one-frame lag between the column and inventory.
                self.wait(.075)
                final = self.inventory_delta(initial,protected,confirmed_locks=confirmed_locks)
                if final == actual:
                    self.report("log","Нового свитка нет • продаю только появившиеся части")
                    return actual
                if final == expected:
                    return final
            raise FrameNotReady(f"Жду покупку в ячейках {sorted(expected-actual)}")
        return self.read_when_ready("Инвентарь",expected,read)

    def column_changed(self, initial, index, item):
        x = CENTERS[index]
        a,now = self.frame()
        other = now.offers[index]
        if other.name == item.name:
            return False
        if not other.name or np.abs(icon(a,x,0)-icon(initial,x,0)).mean() < 20:
            raise FrameNotReady("Жду смены столбца")
        return True

    def check_main_icon(self, initial, x, item):
        # A missed lock click can leave a menu or tooltip over the shop.
        box = (x-35,187,x+35,236)
        expected = initial[187:236,x-35:x+35].astype("f4")
        current = pixels(capture(box)).astype("f4")
        # Compare the pattern even when the item is dimmed after buying a part.
        a = expected - expected.mean()
        b = current - current.mean()
        score = (a*b).mean() / max(expected.std()*current.std(),1)
        if current.std() < 5 or score < .75:
            raise Stop(f"{item.name} • иконка в ({x}, 210) не подтверждена. Выкуп и продажа отменены")

    def sell_batch(self, initial, purchased, order, gold):
        # Coordinates belong only to this Live session. Learn unknown positions
        # before the first sale, while all the purchased items are still present.
        pending = frozenset(order)
        if not pending or len(pending)!=len(order) or changed_slots(initial,purchased)!=pending:
            raise Stop("Продажа отменена • ячейки покупки не совпадают с очередью")
        for slot in order:
            if slot not in self.sell_targets:
                self.sell_targets[slot] = self.locate_menu(slot,"sell")
                self.click(NEUTRAL)
        def verify_batch():
            a = pixels(capture())
            if changed_slots(initial,a) != pending or changed_slots(purchased,a) & pending:
                raise Stop(f"Ячейка {order[0]} • содержимое инвентаря изменилось")
        self.read_when_ready(f"Ячейка {order[0]}",pending,verify_batch)
        commands = tuple((slot_point(i,self.dx),self.sell_targets[i]) for i in order)
        self.report("log",f"Очередь продажи • ячейки {list(order)}")
        # No screenshots, OCR, retries or cursor parking between these clicks.
        for cell, sell in commands:
            self.click(cell,right=True)
            self.click(sell,menu_row=True)

        def result():
            a, reading = self.frame()
            remaining = changed_slots(initial,a)
            if remaining - pending or changed_slots(purchased,a) & remaining:
                raise Stop("После очереди изменились посторонние вещи. Проверьте инвентарь")
            if remaining:
                raise FrameNotReady(f"Не освободились ячейки {sorted(remaining)}")
            if reading.gold < gold:
                raise FrameNotReady(f"Жду возврата золота • {reading.gold} из {gold}")
            if reading.gold != gold or personal_slots(a) != personal_slots(initial):
                raise Stop("После очереди не восстановлены баланс или инвентарь")
            self.report("purchased",frozenset())

        self.read_when_ready("Проверка очереди",pending,result)

    def purchase_state(self, initial, index, item, slots, *, allow_scroll, start_gold):
        x = CENTERS[index]
        old_icon = icon(initial,x,0)
        expected = set(slots)
        reported = False
        missing_scroll = False

        def read():
            nonlocal reported,missing_scroll
            a, now = self.frame()
            actual = changed_slots(initial,a)
            offer = now.offers[index]
            if actual - expected:
                raise Stop(f"Изменились посторонние ячейки {sorted(actual-expected)}. Продажа отменена")
            if actual == expected and not reported:
                # Inventory can update before the replacement column becomes readable.
                self.report("purchased",frozenset(actual))
                reported = True
            if now.gold == start_gold:
                raise FrameNotReady("Жду списания золота")
            if (allow_scroll and offer.name == item.name and offer.price == 0
                    and offer.owned and actual == set(slots[:-1])):
                return a, now, True
            if offer.price < 0 or offer.name == item.name or np.abs(icon(a,x,0)-old_icon).mean() < 20:
                raise FrameNotReady(f"Не подтверждена смена столбца {index+1}.")
            if actual != expected:
                if (not item.recipe_owned and self.baseline_slots and actual
                        and actual == set(slots[:-1]) and offer.name):
                    if missing_scroll:
                        self.report("log","Столбец сменился без нового свитка")
                        return a, now, False
                    missing_scroll = True
                raise FrameNotReady(f"Жду обновления ячеек {sorted(expected-actual)}")
            return a, now, False

        return self.read_when_ready(f"Столбец {index+1}",slots,read)

    def prepare(self, allowed):
        initial, before = self.frame()
        self.dx = inventory_offset(initial)
        if self.baseline is None:
            occupied = occupied_slots(initial, self.dx)
            self.baseline, self.baseline_slots = initial, occupied
            self.report("inventory", occupied)
            if occupied:
                self.report("log", f"Защищены ячейки {sorted(occupied)}")
        else:
            occupied = self.baseline_slots
            current = occupied_slots(initial, self.dx)
            if current != occupied or changed_slots(self.baseline,initial,after_dx=self.dx):
                if not self.maximum and self.park_from is not None:
                    # Let read_when_ready clear a possible hover on the last menu row.
                    raise FrameNotReady("Жду исходный вид инвентаря")
                if occupied and occupied <= current:
                    raise UnstableInventory("Личные вещи изменились между циклами")
                raise Stop("Личные вещи изменились между циклами")
            if self.previous_gold is not None and before.gold < self.previous_gold:
                raise Stop(f"Баланс не восстановлен. Было {self.previous_gold}, стало {before.gold}")
        # Consume once after the previous sale has been verified. A skipped first
        # column or a retry must not produce a second PNG for the same sweep.
        if self.on_next_shop is not None and not self.cancelled.is_set():
            save, self.on_next_shop = self.on_next_shop, None
            save(initial)
        index = candidate(before, allowed, occupied)
        if index is None:
            selected = [o for o,enabled in zip(before.offers,allowed) if enabled]
            prices = [o.price for o in selected if o.pinned is False]
            if not prices:
                if any(o.pinned is None for o in selected):
                    raise NoOffer("Пин не распознан. Нет доступных столбцов")
                raise NoOffer("Нет выбранных столбцов без закрепления")
            if min(prices)<0:
                raise FrameNotReady("Жду цены предложения")
            if min(prices) >= before.gold:
                raise NoOffer(f"Недостаточно золота. Баланс {before.gold}, минимальная цена {min(prices)}")
            raise NoOffer("Нет подходящей сборки или места для частей и свитка")
        if not self.maximum:
            return initial,before,index,occupied
        item = before.offers[index]
        self.wait(.02)
        current, check = self.frame()
        if personal_slots(current) != occupied or changed_slots(initial,current):
            raise Stop("Инвентарь изменился перед покупкой")
        if before.gold != check.gold or item != check.offers[index]:
            raise FrameNotReady("Жду стабильного предложения")
        return initial,before,index,occupied

    def cycle(self, allowed):
        initial,before,index,occupied = self.read_when_ready("Лавка",(),lambda:self.prepare(allowed))
        return self.single(initial,before,index,occupied)

    def group(self, indices):
        """One F6 group, or one ordinary roll if the next item cannot be grouped."""
        first = indices[0]
        mask = [i==first for i in range(4)]
        if self.maximum or len(indices) == 1:
            return [(first,self.cycle(mask))]
        start = self.read_when_ready("Лавка",(),lambda:self.prepare(mask))
        initial,before,_,protected = start
        plan = group_plan(before,indices,protected)
        if len(plan) < 2:
            return [(first,self.single(*start))]
        self.report("log",f"Групповой выкуп • столбцы {[i+1 for i in plan]}")
        held = frozenset()
        seeded_parts = set()

        def inspect(expected,optional=None):
            a,now = self.frame()
            actual = new_slots(initial,a,protected)
            if actual - expected:
                raise Stop(f"Вне плана появились предметы в ячейках {sorted(actual-expected)}")
            if actual != expected and (optional is None or actual != expected-{optional}):
                raise FrameNotReady(f"Жду новые ячейки {sorted(expected-actual)}")
            return a,now,actual

        def current(now,i):
            old,item = before.offers[i],now.offers[i]
            if (item.name != old.name or item.pinned is not False
                    or item.recipe_owned != old.recipe_owned or item.parts != old.parts
                    or item.has_recipe != old.has_recipe or item.owned_count < old.owned_count
                    or item.owned_count > item.parts or item.price < 0 or item.price >= now.gold):
                raise Stop(f"Столбец {i+1} изменился или не хватает золота. Проверьте покупки")
            return item

        # Only locked seeds are present during this phase. A shared one can
        # replace another seed only if the game itself marks that part as owned.
        ready = None
        for i in plan:
            item = before.offers[i]
            if item.owned:
                continue
            components = component_names(item)
            if components & seeded_parts:
                if ready is None:
                    ready = self.read_when_ready("Общие части",held,lambda:inspect(held))
                item = current(ready[1],i)
                if item.owned:
                    self.report("log",f"{item.name} • общая часть уже заблокирована")
                    continue
            self.report("target",i)
            slot = purchase_slots(item,protected|held)[0]
            self.click((CENTERS[i],316))
            held = self.verify_new(initial,protected,held|{slot})
            self.report("purchased",held)
            self.lock_part(slot)
            seeded_parts.update(components)
            ready = None

        # Reuse each delivery frame for the next price and owned count.
        prior,now,_ = ready or self.read_when_ready("Выкуп группы",held,lambda:inspect(held))
        for i in plan:
            self.report("target",i)
            item = current(now,i)
            if not item.owned:
                raise Stop(f"{item.name} • не подтверждена первая часть. Проверьте покупки")
            x = CENTERS[i]
            slots = purchase_slots(item,protected|held)
            expected = held.union(slots)
            if item.price > 0:
                if self.delay == .075:
                    self.check_main_icon(initial,x,item)
                self.click((x,210))
            elif not item.needs_scroll_click or item.owned_count != item.parts:
                raise Stop(f"{item.name} • не подтверждена цена выкупа")
            if item.needs_scroll_click:
                def already_rolled():
                    return self.read_when_ready(item.name,held,lambda:self.column_changed(initial,i,item))
                self.buy_scroll(x,item,already_rolled=already_rolled if protected else None)

            missing_scroll = False
            def delivered():
                nonlocal missing_scroll
                a,updated,actual = inspect(expected,slots[-1] if protected else None)
                if changed_slots(prior,a) & held:
                    raise Stop("В группе изменились ранее купленные части. Продажа отменена")
                if updated.offers[i].name == item.name or np.abs(icon(a,x,0)-icon(initial,x,0)).mean()<20:
                    raise FrameNotReady(f"Жду обновления столбца {i+1}")
                if updated.gold > now.gold or (item.price > 0 and updated.gold == now.gold):
                    raise FrameNotReady("Жду подтверждения баланса")
                if actual != expected:
                    if not missing_scroll or not updated.offers[i].name:
                        missing_scroll = True
                        raise FrameNotReady("Проверяю, появился ли свиток")
                    self.report("log",f"{item.name} • нового свитка нет")
                return a,updated,actual
            prior,now,held = self.read_when_ready(item.name,expected,delivered)
            self.report("purchased",held)
        order = sale_order(held)
        self.report("log",f"Группа • продажа из ячеек {order}")
        self.sell_in_order(order)
        self.previous_gold = before.gold
        return [(i,before.offers[i].name) for i in plan]

    def lock_part(self, first):
        self.menu(first,"lock")
        if self.verify_lock is not None and self.verify_lock.is_set():
            self.menu(first,"unlock")
            self.report("log", "Блокировка подтверждена • выкуп остатка")
        elif not self.maximum and self.delay == .075:
            self.wait(.075)

    def trade_shard(self, initial, before, index, occupied):
        """Isolate the consumable. Never free a hero slot while the Shard is held."""
        item, x = before.offers[index], CENTERS[index]
        if (not item.is_shard or item.reason(before.gold) != "Доступен" or item.recipe_owned
                or personal_slots(initial) != occupied):
            raise Stop("Shard • не подтверждены ячейки или предложение")
        try:
            slot, = purchase_slots(item, occupied)
        except ValueError as exc:
            raise Stop(str(exc)) from exc
        # The one extra pre-click check prevents an old 9/9 reading from
        # authorizing a purchase after a slot was freed in the meantime.
        current, check = self.frame()
        if (check.offers[index] != item or check.gold != before.gold
                or personal_slots(current) != occupied or changed_slots(initial,current)
                or shard_price(current,x,0) != item.price):
            raise Stop("Shard • состояние изменилось перед покупкой")
        self.report("log", f"Shard • занято 9/9, покупка в тайник {slot}")
        self.click((x,316))
        def received():
            a, now = self.frame()
            actual = new_slots(current,a,occupied)
            if actual - {slot}:
                raise Stop("Shard • неожиданная ячейка. Продажа отменена")
            if (actual != {slot} or now.offers[index].is_shard
                    or np.abs(icon(current,x,0)-icon(a,x,0)).mean() < 20):
                raise FrameNotReady("Жду Shard в тайнике и смену столбца")
            if check.gold-now.gold != item.price:
                raise FrameNotReady("Жду подтверждение цены Shard")
            return a
        bought = self.read_when_ready("Shard", (slot,), received)
        self.report("purchased", (occupied-self.baseline_slots) | {slot})
        self.menu(slot,"sell")
        def refunded():
            a, now = self.frame()
            if changed_slots(bought,a) - {slot}:
                raise Stop("Shard • изменились посторонние ячейки")
            if personal_slots(a) != occupied or changed_slots(current,a) or now.gold < before.gold:
                raise FrameNotReady("Жду продажи Shard и возврата золота")
            return a, now
        result = self.read_when_ready("Shard", (slot,), refunded)
        self.report("purchased", occupied-self.baseline_slots)
        return result

    def single(self, initial,before,index,occupied):
        if before.offers[index].is_shard:
            self.trade_shard(initial,before,index,occupied)
            self.previous_gold = before.gold
            return before.offers[index].name
        check_75 = not self.maximum and self.delay == .075
        x = CENTERS[index]
        item = before.offers[index]
        slots = purchase_slots(item,occupied)
        order = sale_order(slots)
        if occupied.intersection(order):
            raise Stop("В очередь попала личная вещь. Продажа отменена")
        parts = slots if item.recipe_owned else slots[:-1]
        note = "свой свиток" if item.recipe_owned else f"свиток в ячейке {slots[-1]}"
        self.report("log", f"{item.name} • новые части {list(parts)}, {note}")
        if item.owned:
            self.report("log", f"{item.name} • уже есть частей {item.owned_count}, выкуп за {item.price}")
        else:
            first = slots[0]
            def first_part():
                a, step = self.frame()
                actual = changed_slots(initial,a)
                remaining = step.offers[index]
                if actual - {first} or (remaining.name and remaining.name!=item.name):
                    raise Stop("После первой покупки изменился предмет или посторонние ячейки")
                if not actual or not remaining.name or not remaining.owned or remaining.price < 0 or step.gold == before.gold:
                    raise FrameNotReady("Жду первую часть и цену остатка")
                if step.gold > before.gold or remaining.price > step.gold:
                    raise Stop("Не подтверждена цена остатка")

            self.report("log", f"{item.name} • покупка верхней части в ячейку {first}")
            self.click((x,316))
            if self.maximum:
                self.read_when_ready(item.name,(first,),first_part)
            elif has_gaps(occupied):
                self.verify_new(initial,occupied,{first})
            self.report("purchased",frozenset({first}))
            self.lock_part(first)
            if self.maximum:
                self.read_when_ready(item.name,(first,),first_part)
        if check_75:
            self.check_main_icon(initial,x,item)
        self.click((x,210))
        if not self.maximum:
            def rolled():
                return self.read_when_ready(item.name,(),lambda:self.column_changed(initial,index,item))
            if item.needs_scroll_click:
                self.report("purchased",frozenset(parts))
                self.buy_scroll(x,item,already_rolled=rolled if occupied else None)
            if occupied or check_75:
                actual = self.verify_new(initial,occupied,set(slots),
                    optional_scroll=slots[-1] if occupied and not item.recipe_owned else None,rolled=rolled)
                order = sale_order(actual)
            self.sell_in_order(order)
            self.previous_gold = before.gold
            return item.name

        a, now, needs_scroll = self.purchase_state(initial,index,item,slots,allow_scroll=item.needs_scroll_click,
                                                  start_gold=before.gold)
        if needs_scroll:
            self.report("purchased",frozenset(slots[:-1]))
            point = free_recipe(a,x,self.reader)
            if not point:
                self.report("log","Свиток не распознан • прокрутка без клика")
                self.click((x,680),wheel=True)
                def find_scroll():
                    screen, reading = self.frame()
                    offer = reading.offers[index]
                    if changed_slots(initial,screen)!=set(slots[:-1]) or reading.gold!=now.gold:
                        raise Stop("Изменился инвентарь или баланс перед покупкой свитка")
                    if (offer.name and offer.name != item.name) or offer.price > 0:
                        raise Stop("Изменилось предложение перед покупкой свитка")
                    target = free_recipe(screen,x,self.reader)
                    if not target or not offer.name or offer.price!=0 or not offer.owned:
                        raise FrameNotReady("Жду бесплатный свиток")
                    return target
                point = self.read_when_ready(item.name,slots,find_scroll)
            self.report("log",f"Свиток за 0 • клик по иконке {point}")
            self.click(point)
            a, now, _ = self.purchase_state(initial,index,item,slots,allow_scroll=False,start_gold=before.gold)
        if now.gold is None or not 0 <= now.gold < before.gold:
            raise Stop("Не подтверждено списание золота")
        spent = before.gold - now.gold
        if spent != item.price:
            self.report("log", f"{item.name} • цена {item.price}, списано {spent}, разница {spent-item.price:+}")
            if not matches_repricing(before,now,index,spent):
                raise Stop("Списание отличается от цены без подтверждения переоценки лавки")
        self.sell_batch(initial,a,sale_order(new_slots(initial,a,occupied)),before.gold)
        return item.name

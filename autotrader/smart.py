"""F7. Carry locked components across rolls, only selling tracked purchases."""
from dataclasses import dataclass, replace
from time import monotonic

import numpy as np

from .catalog import key
from .inventory import sale_order
from .play import (Live, Stop, FrameNotReady, changed_slots, free_recipe, inventory_offset,
                   matches_repricing, new_slots, personal_slots)
from .smart_plan import Held, assign_slots, keep_slots, plans, read_column, received_scroll
from .vision import CENTERS, icon, recipe_signature


MARK_AFTER_SALES = 3


@dataclass
class Repeat:
    """One column's consecutive purchases of the same offer."""
    name: str
    count: int = 0
    slots: frozenset[int] = frozenset()
    sold: bool = False

    @property
    def waiting(self):
        return bool(self.slots) or self.sold

    def after_sale(self, stock):
        # Only slots from this purchase count. Several parts in one queue
        # and later sales of the remaining parts still mean one attempt.
        if not self.slots.issubset(stock):
            self.slots = frozenset()
            self.sold = True


def verify_payment(before, now, index, same):
    """The shop may show the outstanding recipe price one frame before delivery."""
    price = before.offers[index].price
    spent = before.gold - now.gold
    if spent == price:
        return
    if price > 0 and spent == 0:
        raise FrameNotReady("Жду списание золота")
    if same and 0 < spent < price and now.offers[index].price == price - spent:
        raise FrameNotReady(f"Жду завершения покупки • списано {spent} из {price}")
    if not same and spent >= 0 and matches_repricing(before, now, index, spent):
        return
    # The new card can appear before the final recipe debit. Only retry
    # observation within the delivery deadline, never the bulk purchase.
    if not same and 0 < spent < price:
        raise FrameNotReady(f"Жду завершения списания после смены столбца • списано {spent} из {price}")
    raise Stop(f"F7 • вместо {price} списано {spent}. Проверьте покупки")


class SmartBuyer(Live):
    # F7 can catch a moving recipe at y=803 before the list settles.
    scroll_attempts = 3
    scroll_threshold = 800
    recipe_bottom = 816
    confirm_recipe = True

    def retry_target(self, frame, x, offer, parchment):
        """Only an unpinned, still-free copy of the original parchment is eligible."""
        if offer.price != 0 or offer.recipe_owned or offer.pinned is not False or not offer.enabled:
            return None
        point = free_recipe(frame, x, self.reader)
        if point is None or point[1] >= self.recipe_bottom:
            return None
        cx, cy = point
        patch = frame[cy-18:cy+18, cx-25:cx+25]
        if float((recipe_signature(patch) * recipe_signature(parchment)).sum()) >= .87:
            return point
        return None

    def read_when_ready(self, label, slots, read, *, retry_delay=None):
        # Bound retries of a delayed HUD, especially when a lock did not take.
        deadline = monotonic() + 3
        def bounded():
            try:
                return read()
            except FrameNotReady as exc:
                if monotonic() >= deadline:
                    raise Stop(f"F7 • {exc}. Проверьте ячейки {sorted(slots)}") from exc
                raise
        return super().read_when_ready(label, slots, bounded, retry_delay=retry_delay)

    def columns(self, a, reading, allowed):
        result = []
        for i, offer in enumerate(reading.offers):
            if not allowed[i] or offer.pinned is not False or not offer.enabled:
                continue
            x = CENTERS[i]
            strip = a[281:848, x-123:x+123]
            cached = self.row_cache.get(i)
            if cached and cached[0] == offer and np.array_equal(strip, cached[1]):
                c = cached[2]
            else:
                c = read_column(a, i, offer)
                self.row_cache[i] = (offer, strip.copy(), c)
            if c is not None:
                result.append(c)
        return result

    def lock(self, slot):
        part = self.stock[slot]
        if part.locked:
            return
        if slot in self.baseline_slots or not part.names:
            raise Stop("F7 • нельзя блокировать личную ячейку или свиток")
        self.menu(slot, "lock")
        # This command only inspects the reverse menu entry and closes the menu.
        self.menu(slot, "unlock")
        self.stock[slot] = replace(part, locked=True)

    def show_stock(self):
        self.report("purchased", frozenset(self.stock))

    def scroll_slots(self):
        return {i for i, part in self.stock.items() if part.scroll}

    def inventory_delta(self, initial, protected, *, confirmed_locks=()):
        return new_slots(initial, self.inventory_frame(initial), protected,
                         confirmed_locks=confirmed_locks, known_scrolls=self.scroll_slots())

    def known_recipes(self, reading):
        """Session purchases already have a name and a slot, even if the shop moves them."""
        receipts = {part.scroll for part in self.stock.values() if part.scroll}
        if not receipts:
            return reading
        return replace(reading, offers=tuple(
            replace(o, recipe_owned=True) if key(o.name) in receipts else o
            for o in reading.offers))

    def next_frame(self, previous, expected, retained, *, optional=None, selling=(), confirmed_locks=()):
        a, now = self.frame()
        actual = new_slots(self.baseline, a, self.baseline_slots)
        if actual - expected - set(selling):
            raise Stop(f"F7 • вне плана заняты ячейки {sorted(actual-expected)}")
        remaining = actual.intersection(selling)
        if expected-actual and (optional is None or expected-actual != {optional}):
            raise FrameNotReady(f"Жду ячейки {sorted(expected-actual)}")
        compare = (retained - self.scroll_slots()) | remaining
        if compare:
            changed = changed_slots(previous, a, confirmed_locks=confirmed_locks, slots=compare)
            if changed:
                # A tooltip or a fading HUD overlay may cover a retained icon
                # on the first frame. Only retry the observation, never a click.
                raise FrameNotReady(f"Изменились иконки сохранённых компонентов в ячейках {sorted(changed)}")
        return a, now, actual

    def buy(self, a, before, plan):
        col = plan.column
        i, slots = col.index, plan.slots
        x, item = CENTERS[i], before.offers[i]
        previous = set(self.stock)
        if item.is_shard:
            self.report("target", i)
            return self.trade_shard(a, before, i, self.baseline_slots | previous)
        expected = previous.union(slots)
        if len(expected) != len(previous)+len(slots) or expected & self.baseline_slots:
            raise Stop("F7 • пересечение с занятыми ячейками")
        self.report("target", i)
        self.report("log", f"F7 • столбец {i+1} • {item.name} • цена {item.price}")
        for slot in plan.locks:
            self.lock(slot)
        missing = col.missing
        parts = slots if item.recipe_owned else slots[:-1]
        prior = a
        for pos, seed in enumerate(plan.seeds):
            if pos:
                # Buying a part can move the next row. Refresh only for multi-lock builds.
                def updated_row():
                    screen, state = self.frame()
                    current = state.offers[i]
                    if current.name != item.name or current.pinned is not False:
                        raise Stop("F7 • столбец изменился во время блокировки")
                    visible = read_column(screen, i, current)
                    if visible and current.owned_count == item.owned_count + pos:
                        for row in visible.rows:
                            if row.name == seed.name and not row.owned:
                                return screen, row
                    raise FrameNotReady("Жду следующую часть для блокировки")
                prior, seed = self.read_when_ready(item.name, slots, updated_row)
            slot = parts[0]
            self.report("log", f"F7 • часть {seed.name} → ячейка {slot}")
            self.click((x, seed.y))
            self.verify_new(prior, self.baseline_slots | set(self.stock), {slot},
                            confirmed_locks=plan.locks if pos == 0 else ())
            self.stock[slot] = Held(frozenset([seed.name]))
            self.show_stock()
            self.lock(slot)
            missing[seed.name] -= 1
            parts = parts[1:]
        if item.price > 0:
            self.check_main_icon(a, x, item)
            self.click((x, 210))
        clicked = None
        if item.needs_scroll_click:
            def rolled():
                return self.read_when_ready(item.name, slots, lambda: self.column_changed(a, i, item))
            clicked = self.buy_scroll(x, item, already_rolled=rolled)

        frame, now, actual = self.confirm_delivery(a, before, plan, previous, expected, clicked)
        scroll = None if item.recipe_owned else slots[-1]
        self.stock.update(assign_slots(frame, self.dx, parts, +missing))
        if scroll in actual:
            self.stock[scroll] = Held(scroll=key(item.name))
            current = now.offers[i]
            if current.price == 0 and key(current.name) == key(item.name):
                self.report("log", f"F7 • {item.name} • цена 0, свиток по плану в ячейке {scroll}")
        if set(self.stock) != actual:
            raise Stop("F7 • ячейки расходятся с планом, продажа отменена")
        self.show_stock()
        return frame, now

    def confirm_delivery(self, a, before, plan, previous, expected, clicked):
        """Read until delivery, allowing one verified retry of a free scroll only."""
        i, slots = plan.column.index, plan.slots
        x, item = CENTERS[i], before.offers[i]
        scroll = None if item.recipe_owned else slots[-1]
        can_retry = clicked is not None
        parchment = clicked
        if parchment is None and before.recipe_icons:
            parchment = before.recipe_icons[i]
        missing_once = False
        retry_point = None
        missing_frames = 0
        def delivered():
            nonlocal missing_once, retry_point, missing_frames, can_retry
            last_point, retry_point = retry_point, None
            frame, now, actual = self.next_frame(a, expected, previous, optional=scroll,
                                                  confirmed_locks=plan.locks)
            new = now.offers[i]
            same = key(new.name) == key(item.name)
            if scroll in actual or (new.name and not same):
                can_retry = False
            if not new.name or new.price < 0:
                raise FrameNotReady(f"Жду название и цену столбца {i+1}")
            if not same and np.abs(icon(frame,x,0)-icon(a,x,0)).mean() < 20:
                raise FrameNotReady(f"Жду обновление иконки столбца {i+1}")
            verify_payment(before, now, i, same)
            if same:
                # The paid recipe arrives with the order. Its reserved slot can
                # still look empty on this frame. A separate free scroll can show
                # zero even BEFORE its click, so it still needs a filled slot.
                if new.price == 0:
                    if actual == expected:
                        return frame, now, actual
                    if item.has_recipe and item.price > 0 and scroll is not None and actual == expected - {scroll}:
                        return frame, now, expected
                if actual != expected:
                    if can_retry and actual == expected - {scroll}:
                        missing_frames += 1
                        if missing_frames >= 3:
                            retry_point = self.retry_target(frame, x, new, parchment)
                            if retry_point is not None and retry_point == last_point:
                                return None
                    raise FrameNotReady(f"Жду свиток в ячейке {scroll}")
                if scroll is not None:
                    patch = parchment
                    if patch is None and now.recipe_icons:
                        patch = now.recipe_icons[i]
                    if not received_scroll(frame, scroll, self.dx, patch):
                        raise FrameNotReady(f"Жду подтверждение свитка {item.name} в ячейке {scroll}")
                return frame, now, actual
            if scroll is not None and scroll not in actual and not missing_once:
                missing_once = True
                raise FrameNotReady("Проверяю, появился ли новый свиток")
            return frame, now, actual

        result = self.read_when_ready(item.name, slots, delivered)
        if result is None:
            can_retry = False
            self.report("log", f"F7 • {item.name} • ячейка {scroll} пуста, повторный клик по свитку за 0 {retry_point}")
            self.click(retry_point)
            result = self.read_when_ready(item.name, slots, delivered)
        return result

    def reusable_locked_part(self, slot, frame, now, columns):
        held = self.stock[slot]
        if not held.locked or len(held.names) != 1:
            return None
        for c in columns:
            offer = now.offers[c.index]
            if not offer.owned or offer.pinned is not False or not offer.enabled or offer.price < 0:
                continue
            fresh = read_column(frame, c.index, offer)
            if fresh and held.names.intersection(fresh.owned):
                return offer.name
        return None

    def release(self, a, before, columns, unresolved=()):
        keep = keep_slots(self.stock, columns, unresolved)
        order = sale_order(set(self.stock) - keep)
        if not self.stock:
            return None
        confirmed = {s for s in keep if not self.stock[s].locked}
        self.report("log", f"F7 • план продажи {order}, сохранить {sorted(keep)}, поставить замки {sorted(confirmed)}")
        for slot in sorted(confirmed):
            self.lock(slot)
        if not order:
            self.report("log", "F7 • все оставшиеся части нужны лавке. Свободного места или золота не хватает")
            return None
        # One inventory crop before the entire queue. Never click an inferred
        # empty cell, nor re-read the screen between sales.
        def before_sale():
            locked = self.inventory_frame(a)
            if new_slots(a, locked, self.baseline_slots | set(self.stock),
                         confirmed_locks=confirmed, known_scrolls=self.scroll_slots()):
                raise Stop("F7 • перед продажей изменился инвентарь")
            return locked
        locked = self.read_when_ready("Проверка перед продажей F7", self.stock, before_sale)
        self.report("log", f"F7 • оставляю {sorted(keep)}, продаю {order}")
        self.sell_in_order(order, retained=keep)
        pending_sale = None
        def restored():
            nonlocal pending_sale
            # Compare locked icons to the already verified post-lock crop.
            # The overlay is an allowed change only once, before the queue.
            frame, now, actual = self.next_frame(locked, keep, keep, selling=order)
            if now.gold < before.gold:
                raise Stop("F7 • золото уменьшилось при продаже")
            remaining = actual - keep
            if remaining:
                # No re-clicks. Carry a missed sale only if the exact locked
                # purchase is unchanged and a refreshed offer confirms ownership.
                signature = (remaining, now.gold, now.offers)
                stable = pending_sale == signature
                pending_sale = signature
                target = None
                if stable and len(remaining) == 1 and len(order) > 1 and now.gold > before.gold:
                    slot = next(iter(remaining))
                    target = self.reusable_locked_part(slot, frame, now, columns)
                if not target:
                    raise FrameNotReady(f"Жду освобождения ячеек {sorted(remaining)} после продажи")
                keep.add(slot)
                self.report("log", f"F7 • ячейка {slot} осталась после продажи и нужна для {target}. Сохраняю без повторного клика")
            if not keep and now.gold < self.start_gold:
                raise FrameNotReady("Жду возврата золота")
            return frame, now
        state = self.read_when_ready("Продажа F7", set(order) | keep, restored)
        self.stock = {s: self.stock[s] for s in keep}
        self.show_stock()
        return state

    def check_repeats(self, reading, repeats, marked):
        for i, repeat in list(repeats.items()):
            offer = reading.offers[i]
            if not offer.name or offer.price < 0:
                continue  # The shop may still be refreshing after a sale.
            if key(offer.name) != repeat.name or repeat.name in marked:
                del repeats[i]
            elif repeat.sold:
                repeat.sold = False
                repeat.count += 1
                self.report("log", f"F7 • столбец {i+1} • {offer.name} остался после продажи "
                                   f"• {repeat.count}/{MARK_AFTER_SALES}")
                if repeat.count >= MARK_AFTER_SALES:
                    del repeats[i]
                    marked.add(repeat.name)
                    self.report("marked", repeat.name)
                    self.report("log", f"F7 • {offer.name} • меченый предмет, пропускаю до перезапуска F7")

    def run_smart(self, allowed, pause):
        self.stock = {}
        self.row_cache = {}
        def initial_state():
            frame, reading = self.frame()
            dx = inventory_offset(frame)
            return frame, reading, dx, personal_slots(frame, dx)
        a, reading, self.dx, self.baseline_slots = self.read_when_ready("Лавка F7", (), initial_state)
        self.baseline = a
        self.start_gold = reading.gold
        self.report("inventory", self.baseline_slots)
        pending = set()
        follow = None
        bonus = set()
        repeats = {}
        marked = set()
        while not self.cancelled.is_set():
            # Reuse the last delivery or sale frame. All priority and conflict
            # checks below are pure operations on this frame and our ledger.
            self.check_repeats(reading, repeats, marked)
            reading = self.known_recipes(reading)
            active = [ok and key(o.name) not in marked and not (o.price == 0 and o.recipe_owned)
                      and not (i in repeats and repeats[i].waiting)
                      for i, (ok, o) in enumerate(zip(allowed, reading.offers))]
            columns = self.columns(a, reading, active)
            available = {c.index for c in columns}
            pending.intersection_update(available)
            if not pending:
                pending = available.copy()
                bonus.clear()
            choices = plans(reading, columns, self.baseline_slots, self.stock, pending, follow)
            if not choices:
                # A column can still be mid-refresh. Don't decide
                # what to sell until its new contents are known.
                def incomplete(state):
                    return any(ok and key(o.name) not in marked and
                               (o.pinned is None or (o.pinned is False and (not o.name or o.price < 0)))
                               for ok, o in zip(allowed, state.offers))
                if incomplete(reading):
                    held = set(self.stock)
                    def ready():
                        frame, now, _ = self.next_frame(a, held, held)
                        if incomplete(now):
                            raise FrameNotReady("Жду обновление лавки перед продажей")
                        return frame, now
                    a, reading = self.read_when_ready("Проверка лавки F7", held, ready)
                    continue
                unresolved = [o.name for i,o in enumerate(reading.offers)
                              if active[i] and o.pinned is False and i not in available]
                state = self.release(a, reading, columns, unresolved)
                if state is None:
                    self.report("log", "F7 • нет доступного безопасного выкупа")
                    return
                a, reading = state
                for repeat in repeats.values():
                    repeat.after_sale(self.stock)
                follow = None
                continue
            plan = choices[0]
            i = plan.column.index
            bought = reading.offers[i]
            a, reading = self.buy(a, reading, plan)
            current = reading.offers[i]
            same = key(current.name) == key(bought.name)
            if same:
                repeat = repeats.setdefault(i, Repeat(key(bought.name)))
                repeat.slots = frozenset(plan.slots).intersection(self.stock)
            if i not in pending:
                bonus.add(i)
            pending.discard(i)
            # One immediate repeat per column while other originals are waiting.
            follow = i if i not in bonus else None
            message = f"подтверждён выкуп {bought.name} в столбце {i+1}" if same else f"обновлён столбец {i+1}"
            self.report("done", f"F7 • {message}")
            if self.cancelled.wait(pause):
                return

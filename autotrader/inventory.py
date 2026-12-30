from autotrader.shop import purchase_for, next_action

CENTERS = {i: (x, y) for i, (x, y) in enumerate(
    ((x, y) for y in (962, 1010, 1056) for x in (1150, 1215, 1280)), 1)}
STASH = {i: x for i,x in enumerate(range(1672,1883,42),10)}
BACKPACK = range(7,10)


def slot_point(slot, dx=0):
    if slot in STASH:
        return STASH[slot], 920
    x, y = CENTERS[slot]
    return x+dx, y


def sell_point(slot, dx=0):
    """Centre of the Sell row at 1920×1080, relative to the slot click."""
    x, y = slot_point(slot, dx)
    if slot in STASH:
        # Only the first stash slot has room for the menu on its right.
        return x + (120 if slot == 10 else -120), y + 22
    # The bottom edge pushes the second row and backpack menus upwards.
    return x + 120, y + (24, 8, -38)[(slot - 1) // 3]


def route(parts, occupied=(), owned_count=0, *, recipe_owned=False):
    """Parts fill all groups in order. A scroll uses the backpack, then the stash."""
    if not 1 <= parts <= 6 or not 0 <= owned_count <= parts:
        raise ValueError("Проверьте количество частей")
    used = set(occupied)
    count = parts - owned_count
    components = [i for i in (*CENTERS, *STASH) if i not in used][:count]
    used.update(components)
    scroll = next((i for i in (*BACKPACK, *STASH) if i not in used), None)
    if len(components) != count or (not recipe_owned and scroll is None):
        raise ValueError("Не хватает места для частей и свитка с учётом тайника")
    if recipe_owned:
        if not components:
            raise ValueError("Все части и свиток уже есть")
        return tuple(components)
    return (*components, scroll)


def purchase_slots(offer, occupied):
    if offer.is_shard:
        used = set(occupied)
        if not CENTERS.keys() <= used:
            raise ValueError("Для Shard нужны все 9 занятых ячеек")
        slot = next((i for i in STASH if i not in used), None)
        if slot is None:
            raise ValueError("Для Shard нет места в тайнике")
        return (slot,)
    return route(offer.parts, occupied, offer.owned_count, recipe_owned=offer.recipe_owned)


def sale_order(slots):
    """Sell rightmost stash slots first, before freeing backpack slots."""
    return sorted(slots, key=lambda i: -i if i in STASH else i)


def simulate(parts, separate_scroll=False, lock_ok=True, *, hidden=None,
             reveal=True, changed=True):
    """Каждый кадр — подпись, позиция курсора и снимок занятых слотов."""
    slots = route(parts)
    items = {1: "Часть 1"}
    yield "Куплена первая часть", None, items.copy()
    yield "ПКМ по первой части", 1, items.copy()
    yield "Выбрать «Отключить сборку»", 1, items.copy()
    if not lock_ok:
        yield "Стоп. Блокировка не подтверждена", 1, items.copy()
        return
    items[1] = "Часть 1 • блок"
    yield "В меню доступно «Включить сборку». Блокировка подтверждена", 1, items.copy()
    items.update({i: f"Часть {i}" for i in slots[1:-1]})
    mode = purchase_for(not separate_scroll)
    if separate_scroll:
        yield "Главная иконка неактивна. Все части куплены, «Всего» 0", None, items.copy()
        visible = not (parts > 4 if hidden is None else hidden)
        action = next_action(mode, changed=False, parts_owned=True,
                             scroll_visible=visible, scroll_price=0)
        if action == "scroll_column":
            yield "Прокрутить только выбранный столбец и проверить его повторно", None, items.copy()
            action = next_action(mode, changed=False, parts_owned=True,
                                 scroll_visible=reveal, scroll_price=0, scrolled=True)
        if action != "click_recipe":
            yield "Стоп. Свиток не найден после прокрутки", None, items.copy()
            return
        yield "Нажать на строку рецепта за 0 золота", None, items.copy()
    else:
        yield "Клик по главной иконке выкупает части вместе с рецептом", None, items.copy()
    if next_action(mode, changed=changed, clicked=separate_scroll) != "complete":
        yield "Стоп. Смена столбца не подтверждена", None, items.copy()
        return
    items[7] = "Рецепт"
    yield "Столбец обновился. Продаём по исходному маршруту", None, items.copy()
    for i in slots:
        yield f"ПКМ по ячейке {i} → Продать", i, items.copy()
        del items[i]
        yield f"Продажа из ячейки {i} подтверждена", i, items.copy()
    yield f"Продано {len(slots)}. Заново прочитать цены и «Есть у вас»", None, {}

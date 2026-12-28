from autotrader.shop import purchase_for, next_action

CENTERS = {i: (x, y) for i, (x, y) in enumerate(
    ((x, y) for y in (962, 1010, 1056) for x in (1150, 1215, 1280)), 1)}


def route(parts):
    if not 1 <= parts <= 6:
        raise ValueError("Поддерживается от 1 до 6 частей")
    return (*range(1, parts + 1), 7)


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

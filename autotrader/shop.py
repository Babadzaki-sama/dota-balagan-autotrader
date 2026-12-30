from dataclasses import dataclass
from enum import Enum

SHARD = "Aghanim's Shard"

class Purchase(Enum):
    INCLUDED = "Свиток в выкупе"
    DIRECT = "Клик по свитку"
    UNKNOWN = "Не проверено"


def purchase_for(has_recipe):
    """Признак обычной сборки из справочника. None означает нехватку данных."""
    if has_recipe is None:
        return Purchase.UNKNOWN
    return Purchase.INCLUDED if has_recipe else Purchase.DIRECT


def next_action(mode, *, changed, scroll_visible=False, scroll_price=None,
                parts_owned=False, scrolled=False, clicked=False):
    """Состояние после единственного клика по основной иконке."""
    if changed:
        return "complete"
    if mode == Purchase.INCLUDED or clicked or not parts_owned:
        return "stop"
    if not scroll_visible:
        return "stop" if scrolled else "scroll_column"
    return "click_recipe" if scroll_price == 0 else "stop"


@dataclass(frozen=True)
class Offer:
    name: str
    price: int
    parts: int  # физические части без свитка
    enabled: bool = True
    owned: bool = False
    has_recipe: bool | None = None
    owned_count: int = 0
    pinned: bool | None = False
    recipe_owned: bool = False

    @property
    def is_shard(self):
        return self.name.replace("’", "'").casefold() == SHARD.casefold()

    @property
    def needs_scroll_click(self):
        return not self.is_shard and self.has_recipe is False and not self.recipe_owned

    @property
    def pin_status(self):
        if self.pinned is None:
            return "Пин не распознан"
        return "Закреплено" if self.pinned else ""

    def reason(self, gold):
        if self.pin_status:
            return self.pin_status
        if not self.enabled:
            return "Исключён"
        if self.owned:
            return "Есть у вас"
        if not self.name.strip() or self.price <= 0 or not 1 <= self.parts <= 6:
            return "Проверить данные"
        if self.price >= gold:
            return "Цена = балансу" if self.price == gold else f"Не хватает {self.price - gold}"
        return "Доступен"


def choose(offers, gold):
    if len(offers) != 4 or gold < 0:
        raise ValueError("Нужны четыре предложения и неотрицательный баланс")
    return min((i for i, offer in enumerate(offers) if offer.reason(gold) == "Доступен"),
               key=lambda i: offers[i].price, default=None)

"""Справочник прямых компонентов. Цены и порядок строк лавки не определяет."""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
BASE = json.loads((DATA / "items_742.json").read_text(encoding="utf-8"))["items"]
EVENT = json.loads((DATA / "midway.json").read_text(encoding="utf-8"))
SPECIAL = {**EVENT["antiques"], **EVENT["intermediates"], **EVENT["level_upgrades"]}


def key(name):
    return " ".join(name.replace("’", "'").casefold().split())


def recipes(name, midway=True):
    for group in ([SPECIAL, BASE] if midway else [BASE]):
        for title, entry in group.items():
            if key(title) == key(name):
                return [] if entry.get("inferred") else entry["recipes"]
    return []


def suggestion(name):
    """При разных размерах сборок не угадывать число занятых ячеек."""
    variants = recipes(name)
    sizes = {len(r["parts"]) for r in variants}
    flags = {r["has_recipe"] for r in variants}
    return (next(iter(sizes)) if len(sizes) == 1 else None,
            next(iter(flags)) if len(flags) == 1 else None)

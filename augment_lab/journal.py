"""Local Dota shop dataset. No input except reading the F8 stop key."""
import argparse
from datetime import datetime
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from .geometry import CENTERS, layout
from .scanner import AugmentScanner

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / '.dev' / 'augment_log'


def timestamp():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')


def shop_frame():
    """The application checks foreground both before and after grabbing."""
    from autotrader.play import capture, window, Stop
    import win32gui as gui
    x, y = window()
    hwnd = gui.GetForegroundWindow()
    if any(gui.WindowFromPoint((x+xx, y+yy)) != hwnd
           for xx in (110, 490, 900, 1360, 1740) for yy in (155, 450, 775, 975)):
        raise Stop('Лавка перекрыта другим окном')
    image = capture()
    a = np.asarray(image)
    centers, off = layout(a)
    if off != (0, 0) or image.size != (1920, 1080):
        raise ValueError('Нужен полный кадр игры')
    if centers != CENTERS:
        raise ValueError('Ожидание обычной лавки с четырьмя столбцами')
    return a, centers


def appearance(a, centers):
    # Main shop icons and part lists, excluding animated border, hero and gold.
    return np.stack([a[186:835:4, x-112:x+112:4].astype('i2') for x in centers])


def different(old, new):
    if old is None or old.shape != new.shape:
        return True
    # Bright animated relic backgrounds should not create duplicate frames.
    diff = np.abs(old-new) > 42
    return bool(np.any(diff[:, :13, 20:36].mean(axis=(1,2,3)) > .12) or
                np.any(diff[:, 16:22, 19:45].mean(axis=(1,2,3)) > .035) or
                np.any(diff[:, 25:, 1:46].mean(axis=(1,2,3)) > .055))


@lru_cache(maxsize=1)
def hud_reader():
    from autotrader.vision import Reader
    return Reader()


def details(a, centers):
    """Read the exact same image. Missing totals are never sums of visible parts."""
    from autotrader.vision import icon, match_title, money_area, pin_state, price_area
    reader = hud_reader()
    offers = []
    for x in centers:
        name = reader.identify(icon(a, x, 0))
        if not name:
            title, score, margin = match_title(a, x, 0)
            if score >= .58 and margin >= .18:
                name = title
        offers.append(dict(name=name or None, price=reader.number(price_area(a, x, 0)),
                           pinned=pin_state(a, x, 0)))
    return reader.number(money_area(a, 0, 0), True), offers


def write_json(path, data):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    tmp.replace(path)


def reindex(hero=None, folder=LOGS):
    """Re-read only our local journal images. Preserve capture time, events and notes."""
    engine = AugmentScanner()
    index = []
    for path in sorted(folder.rglob('*.png')):
        target = path.with_suffix('.json')
        meta = json.loads(target.read_text('utf8')) if target.exists() else {}
        with Image.open(path) as image:
            if image.size != (1920, 1080):
                continue
            a = np.asarray(image.convert('RGB'))
        centers, _ = layout(a)
        scan = engine.scan(a, meta.get('hero') or hero)
        gold, offers = details(a, centers)
        meta.setdefault('time', datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat())
        meta.setdefault('reason', path.stem)
        meta.update(engine.export(scan), file=path.name, centers=centers, gold=gold, offers=offers)
        write_json(target, meta)
        index.append(dict(time=meta['time'], image=path.relative_to(folder).as_posix(),
                          data=target.relative_to(folder).as_posix(), gold=gold,
                          offers=offers, prices=[dict(column=p.column, row=p.row, owned=p.owned,
                          current_price=p.current_price, discount_percent=p.discount_percent)
                          for p in scan.components]))
    if index:
        write_json(folder/'index.json', sorted(index, key=lambda item: item['time']))
    return len(index)


class Journal:
    def __init__(self, folder=None, hero=None, limit=150):
        self.folder = Path(folder) if folder else LOGS / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        self.folder.mkdir(parents=True, exist_ok=True)
        self.engine = AugmentScanner()
        if hero and hero not in self.engine.catalog.heroes:
            raise ValueError('Неизвестный герой')
        self.hero = hero
        self.limit = limit
        self.count = 0
        self.previous = None
        self.last_reading = None
        self.events = self.folder/'events.jsonl'
        self.event('start', hero=hero, limit=limit)

    def event(self, event, **fields):
        with self.events.open('a', encoding='utf8') as f:
            f.write(json.dumps(dict(time=timestamp(), event=event, **fields), ensure_ascii=False)+'\n')

    def record(self, a, reason, *, offers=None, gold=None, occupied=None, force=False):
        if self.count >= self.limit:
            raise RuntimeError('Достигнут лимит кадров')
        centers, offset = layout(a)
        if a.shape != (1080,1920,3) or offset != (0,0):
            raise ValueError('Не подтверждена лавка')
        sample = appearance(a, centers)
        stamp = timestamp()
        result = self.engine.scan(a, self.hero)
        if offers is None or gold is None:
            gold, offers = details(a, centers)
        unknown = sum(not c.augment_id for c in result.augments)
        # Relic glows can change hundreds of pixels with identical prices.
        # Conversely a price can change by a single digit with almost no motion.
        reading = (result.signature(), offers, gold)
        if not force and reading == self.last_reading:
            if not unknown or not different(self.previous, sample):
                return None
        meta = self.engine.export(result)
        name = f'{self.count+1:04d}_'+datetime.now().strftime('%H%M%S_%f')
        meta.update(time=stamp, reason=reason, file=name+'.png', centers=centers,
                    gold=gold, offers=offers, occupied=sorted(occupied) if occupied is not None else None)
        base = self.folder/name
        Image.fromarray(a).save(base.with_suffix('.tmp'), 'PNG', compress_level=2)
        base.with_suffix('.tmp').replace(base.with_suffix('.png'))
        write_json(base.with_suffix('.json'), meta)
        self.event('frame', file=meta['file'], reason=reason, columns=len(centers),
                   gold=gold, cards=len(result.augments), unknown=unknown)
        self.previous = sample
        self.last_reading = reading
        self.count += 1
        return meta


def main():
    parser = argparse.ArgumentParser(description='Записывать только видимую лавку Dota 2. F8 — стоп.')
    parser.add_argument('--seconds', type=int, default=300)
    parser.add_argument('--limit', type=int, default=150)
    parser.add_argument('--hero')
    parser.add_argument('--reindex', action='store_true', help='Повторно прочитать PNG из .dev/augment_log без игры')
    args = parser.parse_args()
    if args.reindex:
        print('Обновлено кадров', reindex(args.hero))
        return
    import ctypes
    import win32api
    from autotrader.play import Stop
    ctypes.windll.user32.SetProcessDPIAware()
    log = Journal(hero=args.hero, limit=args.limit)
    print(log.folder, flush=True)
    end = time.monotonic()+args.seconds
    candidate = None
    last_error = ''
    try:
        while time.monotonic() < end and log.count < args.limit:
            if win32api.GetAsyncKeyState(0x77) & 0x8000:
                break
            try:
                a, centers = shop_frame()
            except (Stop, ValueError) as exc:
                if last_error != str(exc):
                    log.event('pause', reason=str(exc))
                    last_error = str(exc)
                candidate = None
                time.sleep(.2)
                continue
            last_error = ''
            sample = appearance(a, centers)
            if candidate is not None and not different(candidate, sample):
                meta = log.record(a, 'stable')
                if meta:
                    print(meta['file'], len(meta['augments']), flush=True)
            candidate = sample
            time.sleep(.17)
    finally:
        log.event('end', saved=log.count)


if __name__ == '__main__':
    main()

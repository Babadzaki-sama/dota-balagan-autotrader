"""Run with python -m augment_lab.tester. No game input or global hooks."""
import argparse
import json
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw
from . import AugmentScanner
from .calibrate import samples

RARITY = {
    'common': ('Обычная', '#43dd98'), 'uncommon': ('Необычная', '#60b9ff'),
    'rare': ('Редкая', '#e290ff'), 'legendary': ('Легендарная', '#ffcf53'),
    'eldritch': ('Жуткая', '#ff707c')
}
METHOD = {
    'pattern': 'Образец', 'font': 'Шрифт', 'family': 'Тип эффекта',
    'unique_title': 'Единственный вариант', 'partial': 'Обрезано',
    'title_only': 'Только название', 'hero_mismatch': 'Другой герой', 'unknown': 'Не определено'
}
NAMES = {
    'cooldown': 'Перезарядка', 'attack_speed': 'Скорость атаки', 'damage': 'Урон',
    'bonus_move_speed': 'Скорость передвижения', 'bonus_attack_speed': 'Скорость атаки',
    'attack_damage': 'Доля урона от атаки', 'movement_speed': 'Скорость передвижения',
    'self_speed_wex': 'Скорость и восстановление', 'lifesteal': 'Вампиризм',
    'additional_levels': 'Уровень способности', 'damage_per_creep': 'Урон за цель',
    'damage_per_second_exort': 'Урон в секунду и время', 'spell_amp_pct': 'Урон заклинаний',
    'hp_regen': 'Восстановление здоровья', 'shop_price_pct': 'Цены в лавке',
    'radius': 'Радиус', 'bonus_damage_per_unit_kill': 'Урон за убийство',
    'armor': 'Броня', 'heal_per_second': 'Лечение в секунду', 'duration': 'Длительность',
    'delayed_heal_amplification': 'Увеличение лечения', 'crit_multiplier': 'Критический урон',
    'efficacy_pct': 'Мощь способности', 'intelligence': 'Интеллект', 'agility': 'Ловкость',
    'strength': 'Сила', 'health': 'Здоровье', 'all_stats': 'Все атрибуты', 'mana': 'Мана',
    'charge_restore_time': 'Время восстановления заряда', 'void_mark_damage': 'Урон метки',
}


def describe(card):
    label = card.augment_id.rsplit('.', 1)[-1]
    return NAMES.get(label, label.replace('_', ' ') or 'Не определено')


def price_labels(part):
    price = 'Есть' if part.owned else '?' if part.current_price is None else f'{part.current_price:,}'.replace(',', ' ')
    badge = '—' if not part.has_discount else '?' if part.discount_percent is None else f'{part.discount_percent}%'
    return price, badge


def display_image(image, result, selected=None):
    dx, dy = result.offset
    annotated = image.convert('RGB')
    draw = ImageDraw.Draw(annotated)
    if isinstance(selected, str) and selected.startswith('p'):
        draw.rectangle(result.components[int(selected[1:])].header_box, outline='#ffffff', width=2)
    for idx, card in enumerate(result.augments):
        color = RARITY[card.rarity][1]
        focus = selected == idx
        draw.rectangle(card.box, outline='#ffffff' if focus else color, width=3 if focus else 2)
        if focus:
            draw.rectangle(card.header_box, outline='#ffffff', width=2)
        x, y = card.box[:2]
        draw.rectangle((x-18, y, x+2, y+15), fill=color)
        draw.text((x-16, y+1), str(idx+1), fill='black')
    left, right = (65, 1578) if result.column_count == 5 else (202, 1414)
    return annotated.crop((max(0, left+dx), max(0, 108+dy),
                           min(image.width, right+dx), min(image.height, 852+dy)))


def save(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf8')


def batch(files, engine, hero, output):
    rows, times = [], []
    for f in files:
        try:
            with Image.open(f) as im:
                a = im.convert('RGB')
            result = engine.scan(a, hero)
            item = engine.export(result)
            times.append(result.elapsed_ms)
            known = sum(bool(c.augment_id) for c in result.augments)
            print(f'{f.name}  {known}/{len(result.augments)}  {result.elapsed_ms:.2f} ms')
            if len(files) == 1:
                for part in result.components:
                    price, badge = price_labels(part)
                    print(f'  {part.column}.{part.row}  Цена {price}  Скидка {badge}')
                for c in result.augments:
                    print(f'  {c.column}.{c.row}  {c.rarity}  {c.title}  {c.augment_id or c.method}')
        except (ValueError, OSError) as exc:
            item = {'error': str(exc)}
            print(f'{f.name}  {exc}')
        rows.append({'file': f.name, **item})
    if output:
        save(output, rows)
    if times:
        print(f'Кадров {len(times)}/{len(files)}  ·  медиана {median(times):.2f} мс')
    return int(not times or len(times) != len(files))


class Window:
    def __init__(self, root, engine, hero):
        import tkinter as tk
        from tkinter import ttk
        self.root, self.engine = root, engine
        self.image = self.result = None
        self.files = samples()
        self.index = -1
        root.title('Балаган безумия  ·  Примочки  /  Тестер')
        root.configure(bg='#101722')
        root.geometry(f'{min(1260, root.winfo_screenwidth()-45)}x{min(922, root.winfo_screenheight()-105)}')
        root.minsize(945, 630)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('TButton', background='#29394d', foreground='#edf4ff', borderwidth=0, padding=7)
        style.map('TButton', background=[('active', '#425772')])
        style.configure('Treeview', background='#172130', fieldbackground='#172130',
                        foreground='white', rowheight=24, borderwidth=0)
        style.configure('Treeview.Heading', background='#29394d', foreground='#e1eaf4')
        style.map('Treeview', background=[('selected', '#354c65')])
        toolbar = tk.Frame(root, bg='#101722')
        toolbar.grid(row=0, column=0, sticky='ew', padx=12, pady=10)
        for name, fn in [('Открыть снимок', self.open), ('‹', lambda: self.step(-1)),
                         ('Примеры ›', lambda: self.step(1)), ('Снять экран через 3 с', self.capture),
                         ('Запомнить', self.teach), ('Сохранить JSON', self.export)]:
            ttk.Button(toolbar, text=name, command=fn, width=3 if name == '‹' else None).pack(side='left', padx=3)
        self.keys = [None, *engine.catalog.heroes]
        self.hero = ttk.Combobox(toolbar, values=['Все герои', *engine.catalog.heroes.values()],
                                 width=20, state='readonly')
        self.hero.current(self.keys.index(hero))
        self.hero.pack(side='right', padx=4)
        self.hero.bind('<<ComboboxSelected>>', lambda _: self.analyze())
        self.canvas = tk.Canvas(root, bg='#0b1019', highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky='nsew', padx=14)
        self.canvas.bind('<Configure>', self.redraw)
        self.status = tk.StringVar(value='Откройте снимок лавки или выберите пример.')
        tk.Label(root, textvariable=self.status, anchor='w', bg='#101722',
                 fg='#b5d1f0', font=('Segoe UI', 10)).grid(row=2, column=0, sticky='ew', padx=15, pady=6)
        cols = [('№', 33), ('Столбец', 65), ('Часть', 53), ('Цена', 70), ('Скидка', 64), ('Редкость', 100),
                ('Способность или сувенир', 203), ('Эффект', 220), ('Распознавание', 148)]
        box = ttk.Frame(root)
        box.grid(row=3, column=0, sticky='ew', padx=14)
        self.table = ttk.Treeview(box, columns=[k for k, _ in cols], show='headings', height=9)
        for k, width in cols:
            self.table.column(k, width=width, minwidth=30, stretch=width>95)
            self.table.heading(k, text=k)
        for rarity, (_, color) in RARITY.items():
            self.table.tag_configure(rarity, foreground=color)
        scroll = ttk.Scrollbar(box, command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        self.table.pack(side='left', fill='x', expand=True)
        self.table.bind('<<TreeviewSelect>>', self.redraw)
        self.detail = tk.StringVar(value='Выберите строку, чтобы подсветить компонент и увидеть его ID.')
        tk.Label(root, textvariable=self.detail, anchor='w', bg='#101722',
                 fg='#cbd9ec').grid(row=4, column=0, sticky='ew', padx=15, pady=8)
        if self.files:
            self.step(1)

    def open(self):
        from tkinter import filedialog
        filename = filedialog.askopenfilename(filetypes=[('Снимок', '*.png *.webp *.jpg *.jpeg *.bmp')])
        if filename:
            self.load(Path(filename))

    def step(self, delta):
        if self.files:
            self.index = (self.index+delta) % len(self.files)
            self.load(self.files[self.index])
        else:
            self.open()

    def load(self, path):
        try:
            with Image.open(path) as im:
                self.image = im.convert('RGB')
            self.source = path.name
            self.analyze()
        except (ValueError, OSError) as exc:
            self.clear(str(exc))

    def capture(self):
        self.root.withdraw()
        self.root.after(3000, self.grab)

    def grab(self):
        from PIL import ImageGrab
        try:
            first = ImageGrab.grab().convert('RGB')
            self.root.after(140, lambda: self.finish(first))
        except OSError as exc:
            self.root.deiconify()
            self.clear(str(exc))

    def finish(self, first):
        from PIL import ImageGrab
        try:
            self.image = ImageGrab.grab().convert('RGB')
            self.source = 'Основной экран'
            self.analyze(first)
        except OSError as exc:
            self.clear(str(exc))
        finally:
            self.root.deiconify()

    def clear(self, message):
        self.result = self.image = None
        self.table.delete(*self.table.get_children())
        self.canvas.delete('all')
        self.status.set(message)
        self.detail.set('')

    def analyze(self, first=None):
        if self.image is None:
            return
        hero = self.keys[self.hero.current()]
        try:
            previous = self.engine.scan(first, hero) if first is not None else None
            r = self.engine.scan(self.image, hero)
            if previous:
                r = self.engine.compare(previous, r)
        except ValueError as exc:
            self.clear(str(exc))
            return
        self.result = r
        self.table.delete(*self.table.get_children())
        by_part = {}
        for i, a in enumerate(r.augments):
            by_part.setdefault((a.column, a.row), []).append((i, a))
        for j, p in enumerate(r.components):
            cards = by_part.get((p.column, p.row), ())
            if not cards:
                self.table.insert('', 'end', iid=f'p{j}', values=(
                    '—', p.column, p.row, *price_labels(p), '—', '—', '—', '—'))
            for i, a in cards:
                label = 'Штраф к бонусу' if a.attached_penalty else 'Штраф' if a.rarity == 'eldritch' else '—'
                values = ('', '') if a.attached_penalty else price_labels(p)
                self.table.insert('', 'end', iid=str(i), tags=(a.rarity,), values=(
                    i+1, a.column, a.row, *values, RARITY[a.rarity][0],
                    a.title or label, describe(a), METHOD[a.method]))
        state = {None: 'Снимок', False: 'Кадры различаются, повторите замер', True: 'Два чтения совпали'}
        known = sum(bool(a.augment_id) for a in r.augments)
        self.status.set(f'{self.source}    ·    {state[r.stable]}    ·    Видно {len(r.augments)}'
                        f'    ·    Определено {known}    ·    {r.elapsed_ms:g} мс    ·    Из кэша {r.cached_columns}/{r.column_count}')
        self.detail.set('Выберите строку для подсветки. Номер части отсчитывается от первой видимой строки.')
        self.redraw()

    def redraw(self, event=None):
        from PIL import ImageTk
        if self.result is None:
            return
        selection = self.table.selection()
        idx = selection[0] if selection else None
        if idx and idx.startswith('p'):
            self.detail.set('Компонент без видимой примочки. Цена считана с экрана.')
        elif idx is not None:
            idx = int(idx)
            a = self.result.augments[idx]
            self.detail.set(f'{a.augment_id or METHOD[a.method]}    ·    Сходство {a.similarity:.3f}'
                            '    ·    Цена с экрана, значения эффектов из справочника')
        image = display_image(self.image, self.result, idx)
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        image.thumbnail((max(1, w), max(1, h)), Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.delete('all')
        self.canvas.create_image(w//2, h//2, image=self.photo)

    def export(self):
        from tkinter import filedialog, messagebox
        if self.result is None:
            self.status.set('Сначала откройте снимок лавки.')
            return
        filename = filedialog.asksaveasfilename(initialfile='augment_scan.json', defaultextension='.json')
        if filename:
            try:
                save(filename, {'file': self.source, **self.engine.export(self.result)})
            except OSError as exc:
                messagebox.showerror('Не удалось сохранить', str(exc))

    def teach(self):
        import tkinter as tk
        from tkinter import ttk, messagebox
        from PIL import ImageTk
        selection = self.table.selection()
        if not selection or selection[0].startswith('p') or self.result is None:
            self.detail.set('Сначала выберите строку примочки.')
            return
        card = self.result.augments[int(selection[0])]
        if card.method == 'partial' or self.result.stable is False:
            self.detail.set('Для обучения нужен полный снимок без смены предложения.')
            return
        cat = self.engine.catalog
        hero = self.result.hero
        if card.rarity == 'eldritch':
            options = {f'{NAMES.get(k, k)}  ·  {k}': 'eldritch.'+k for k in cat.eldritch}
        else:
            options = {f'{name}  ·  {key}': key for key, (name, pool, _) in cat.entries.items()
                       if not hero or not pool or hero in pool}
        dialog = tk.Toplevel(self.root)
        dialog.title('Подтверждение образца')
        dialog.transient(self.root)
        dialog.grab_set()
        crop = self.image.crop(card.box)
        pic = ImageTk.PhotoImage(crop.resize((crop.width*2, crop.height*2)))
        label = ttk.Label(dialog, image=pic)
        label.image = pic
        label.pack(pady=8)
        ttk.Label(dialog, text='Фильтр по названию или ID. Выберите точный эффект из списка.').pack()
        query = tk.StringVar(value=card.title)
        search = ttk.Entry(dialog, textvariable=query, width=84)
        search.pack(fill='x', padx=10, pady=6)
        choices = tk.Listbox(dialog, width=96, height=9, exportselection=False)
        choices.pack(padx=10)

        def update(*_):
            choices.delete(0, 'end')
            for name in sorted(options):
                if query.get().casefold() in name.casefold():
                    choices.insert('end', name)

        def confirm():
            if not choices.curselection():
                return
            key = options[choices.get(choices.curselection()[0])]
            try:
                self.engine.learn(self.image, card, key)
            except (OSError, ValueError) as exc:
                messagebox.showerror('Образец не сохранён', str(exc), parent=dialog)
                return
            dialog.destroy()
            self.analyze()
            self.detail.set('Сохранён локальный образец  ·  '+key)

        query.trace_add('write', update)
        update()
        search.focus_set()
        ttk.Button(dialog, text='Сохранить выбранный образец', command=confirm).pack(pady=10)


def main():
    parser = argparse.ArgumentParser(description='Тестер распознавания примочек')
    parser.add_argument('files', nargs='*', type=Path)
    parser.add_argument('--samples', action='store_true', help='проверить снимки проекта')
    parser.add_argument('--json', type=Path, help='выгрузить результаты проверки')
    parser.add_argument('--hero', help='ключ героя из hero_augments.json')
    args = parser.parse_args()
    engine = AugmentScanner()
    if args.hero and args.hero not in engine.catalog.heroes:
        parser.error('Неизвестный герой')
    if args.samples or args.files:
        return batch((samples() if args.samples else []) + args.files, engine, args.hero, args.json)
    if args.json:
        parser.error('Укажите снимок или --samples')
    import tkinter as tk
    root = tk.Tk()
    Window(root, engine, args.hero)
    root.mainloop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

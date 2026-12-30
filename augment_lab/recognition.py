"""Small normalized text descriptors. No full-frame OCR, network, or game access."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parent/'.local'/'augment_lab'/'examples'
LABELS = {
    'УРОН': 'damage', 'DAMAGE': 'damage', 'COOLDOWN': 'cooldown', 'LEVELS': 'additional_levels',
    'CHARGE RESTORE TIME': 'charge_restore_time', 'УРОН ОТ МЕТКИ': 'void_mark_damage',
    'ДЛИТЕЛЬНОСТЬ': 'duration', 'ПРОДОЛЖИТЕЛЬНОСТЬ': 'duration', 'DURATION': 'duration',
    'РАДИУС': 'radius', 'RADIUS': 'radius', 'МАКС. ЗАРЯДОВ': 'max_charges',
    'ДАЛЬНОСТЬ ПРИМЕНЕНИЯ': 'cast_range', 'CAST RANGE': 'cast_range',
    'ВАМПИРИЗМ': 'lifesteal', 'ДОП. УРОН': 'bonus_damage', 'БАРЬЕР': 'base_damage_barrier',
    'УРОН В СЕКУНДУ': 'damage_per_second', 'ДОП. СКОРОСТЬ АТАКИ': 'bonus_attack_speed',
    'ЛЕЧЕНИЕ В СЕКУНДУ': 'heal_per_second', 'ДОП. БРОНЯ': 'armor',
    'УВЕЛИЧЕНИЕ ЛЕЧЕНИЯ': 'delayed_heal_amplification', 'КРИТИЧЕСКИЙ УРОН': 'crit_multiplier',
    'ЗАМЕДЛЕНИЕ ПЕРЕДВИЖЕНИЯ': 'movement_slow'
}
PENALTIES = {
    'СКОРОСТЬ ПЕРЕДВИЖЕНИЯ': 'movement_speed', 'СКОРОСТЬ АТАКИ': 'attack_speed',
    'УРОН': 'damage', 'УРОН ОТ ЗАКЛИНАНИЙ': 'spell_amp_pct', 'МАНА': 'mana',
    'ЗДОРОВЬЕ': 'health', 'ЦЕНЫ В ЛАВКЕ': 'shop_price_pct', 'СИЛА': 'strength',
    'ЛОВКОСТЬ': 'agility', 'ИНТЕЛЛЕКТ': 'intelligence', 'ВСЕ АТРИБУТЫ': 'all_stats',
}


def shape(image, size=(112, 12)):
    box = image.getbbox()
    if not box:
        return None
    crop = image.crop(box)
    vec = np.asarray(crop.resize(size, Image.Resampling.BILINEAR), dtype='f').ravel()
    vec -= vec.mean()
    return (crop.width, crop.height, vec / max(1., np.linalg.norm(vec)))


def descriptor(area, size):
    if not area.size:
        return None
    r, g, b = area.transpose(2, 0, 1)
    gray = np.minimum(np.minimum(r, g), b).astype('f')
    # Subtract per-line background before measuring white ink on tinted panels.
    gray -= gray[:, :2].mean(1, keepdims=True)
    peak = gray.max()
    if peak < 20:
        return None
    ink = np.clip((gray / peak - .32) * 400, 0, 255).astype('uint8')
    ink[:, :2] = 0
    ink[ink < 35] = 0
    if np.count_nonzero(ink) < 45:
        return None
    return shape(Image.fromarray(ink), size)


def descriptors(z, red=False):
    if red:
        return None, descriptor(z[3:-2, 4:189], (112, 28))
    return (descriptor(z[3:22, 4:182], (112, 12)),
            descriptor(z[26:-2, 4:181], (112, 28)))


def prefix(z):
    return descriptor(z[27:44, 4:80], (72, 12))


def first_label(z, red):
    """Stop at a two-dot separator, leaving values out of the label descriptor."""
    center = len(z)//2
    line = z[center-9:center+9, 4:188] if red else z[27:44, 4:182]
    if not line.size:
        return None
    g = line.min(2).astype('f')
    g -= g[:, :2].mean(1, keepdims=True)
    if g.max() < 20:
        return None
    ink = g > g.max()*.47
    edges = np.flatnonzero(np.diff(np.r_[False, ink.any(0), False])).reshape(-1, 2)
    for left, right in edges:
        if left < 25 or right-left > 3:
            continue
        dots = ink[:, left:right].any(1)
        if np.count_nonzero(np.diff(np.r_[False, dots, False])) == 4:
            return descriptor(line[:, :left-1], (112, 12))
    return None


def font_patterns(names):
    """Fallback for unseen headings. Fonts are local, never downloaded."""
    for family in ('segoeuib.ttf', 'arialbd.ttf', 'DejaVuSans-Bold.ttf'):
        try:
            font = ImageFont.truetype(family, 32)
        except OSError:
            continue
        for name in names:
            text = name.upper()
            image = Image.new('L', (int(font.getlength(text))+12, 60))
            ImageDraw.Draw(image).text((4, 0), text, font=font, fill=255)
            datum = shape(image)
            if datum is not None:
                w, h, vector = datum
                yield name, (w*10/h, 10, vector)


class Bank:
    def __init__(self, rows):
        rows = list(rows)
        self.names = np.array([key for key, _ in rows], dtype=str)
        self.width = np.array([v[0] for _, v in rows])
        self.height = np.array([v[1] for _, v in rows])
        self.matrix = np.array([v[2] for _, v in rows], dtype='f')

    def match(self, feature, synthetic=False, candidates=None):
        if feature is None or not len(self.names):
            return '', 0.
        w, h, vec = feature
        valid = ((np.abs(self.width-w) <= (max(w*.22, 6) if synthetic else 5)) &
                 (np.abs(self.height-h) <= (5 if synthetic else 3)))
        if candidates is not None:
            valid &= np.isin(self.names, candidates)
        if not valid.any():
            return '', 0.
        sims = np.einsum('ij,j->i', self.matrix, vec)
        sims[~valid] = -1
        i = sims.argmax()
        score = float(sims[i])
        margin = score - sims[self.names != self.names[i]].max(initial=-1)
        if score < (.49 if synthetic else .74) or margin < (.09 if synthetic else .055):
            return '', 0.
        return str(self.names[i]), round(score, 3)


class Catalog:
    def __init__(self):
        data = json.loads((HERE/'hero_augments.json').read_text('utf8'))
        self.heroes = {k: v['name'] for k, v in data['heroes'].items()}
        self.entries, self.by_name = {}, {}
        self.ranks = data['rarity_order']
        self.eldritch = data['eldritch_per_step']
        self.shared = data['shared']
        for hero, item in data['heroes'].items():
            for name, groups in item['abilities'].items():
                self.register(name, groups, (hero,))
        for key, item in data['souvenirs'].items():
            pool = tuple(k for k, v in data['heroes'].items() if key in v['souvenirs'])
            self.register(item['name'], item['augments'], pool)
        for key in self.shared:
            self.register(key.replace('_', ' ').title(), [{'id': 'shared.'+key}], ())

    def register(self, name, groups, heroes):
        for group in groups:
            key = group['id']
            self.entries[key] = (name, heroes, group)
            self.by_name.setdefault(name, []).append(key)

    def values(self, key, rarity):
        if key.startswith('eldritch.'):
            return {'per_step': self.eldritch[key.split('.')[1]]}
        if not key:
            return {}
        index = self.ranks.index(rarity)
        if key.startswith('shared.'):
            v = self.shared[key.split('.')[1]]
            return {'value': v['values'][index] if 'values' in v else v['value'],
                    'unit': v.get('unit')}
        result = {}
        for e in self.entries[key][2]['effects']:
            stat = {'value': e['values'][index]}
            if e.get('direction') == 'decrease':
                stat['value'] *= -1
            if 'alternate_values' in e:
                stat['alternate'] = e['alternate_values'][index]
            if 'unit' in e:
                stat['unit'] = e['unit']
            result[e['stat']] = stat
        return result


class Recognizer:
    def __init__(self, examples=LOCAL):
        self.catalog = Catalog()
        self.examples = Path(examples)
        self.reload()
        self.synthetic = Bank(font_patterns(self.catalog.by_name))
        self.words = Bank(font_patterns(LABELS.keys() | PENALTIES.keys()))

    def reload(self):
        with np.load(HERE/'patterns.npz', allow_pickle=False) as db:
            banks = {}
            for label in ('titles', 'effects', 'prefixes'):
                banks[label] = list(zip(db[label+'_ids'], zip(db[label+'_w'], db[label+'_h'], db[label+'_v'])))
        for file in sorted(self.examples.glob('*.npz')):
            with np.load(file, allow_pickle=False) as db:
                key = str(db['key'])
                def feature(label):
                    return (*db[label+'_size'], db[label])
                if key in self.catalog.entries:
                    banks['titles'].append((self.catalog.entries[key][0], feature('title')))
                elif not key.startswith('eldritch.') or key[9:] not in self.catalog.eldritch:
                    continue
                banks['effects'].append((key, feature('body')))
        for label, rows in banks.items():
            setattr(self, label, Bank(rows))

    def learn(self, z, red, key):
        """One local descriptor per confirmed example, with no screen pixels saved."""
        import hashlib
        title, body = descriptors(z, red)
        if body is None or (not red and title is None):
            raise ValueError('Текст не читается. Выберите полный кадр.')
        if (red and key not in {'eldritch.'+k for k in self.catalog.eldritch}) or (
                not red and key not in self.catalog.entries):
            raise ValueError('ID не соответствует типу карточки.')
        values = {'key': key, 'body_size': body[:2], 'body': body[2]}
        if title is not None:
            values.update(title_size=title[:2], title=title[2])
        digest = hashlib.blake2s(body[2].tobytes() + (title[2].tobytes() if title else b''),
                                 digest_size=10).hexdigest()
        self.examples.mkdir(parents=True, exist_ok=True)
        target = self.examples/(digest+'.npz')
        tmp = target.with_suffix('.tmp')
        with tmp.open('wb') as stream:
            np.savez_compressed(stream, **values)
        tmp.replace(target)
        self.reload()
        return target

    def read(self, z, rarity, hero=None):
        red = rarity == 'eldritch'
        title, body = descriptors(z, red)
        if red:
            labels = ['eldritch.'+s for s in self.catalog.eldritch]
            key, score = self.effects.match(body, candidates=labels)
            if key:
                return '', key, score, 'pattern'
            word, score = self.words.match(first_label(z, True), synthetic=True, candidates=list(PENALTIES))
            if word:
                return '', 'eldritch.'+PENALTIES[word], score, 'font'
            return '', '', 0., 'unknown'
        name, score = self.titles.match(title)
        method = 'pattern'
        if not name:
            name, score = self.synthetic.match(title, synthetic=True)
            method = 'font'
        if not name:
            return '', '', 0., 'unknown'
        keys = self.catalog.by_name[name]
        if hero:
            keys = [k for k in keys if not self.catalog.entries[k][1] or
                    hero in self.catalog.entries[k][1]]
        if not keys:
            return name, '', score, 'hero_mismatch'
        key, similarity = self.effects.match(body, candidates=keys)
        if key:
            return name, key, min(score, similarity), method
        if len(self.catalog.by_name[name]) == 1 and body is not None:
            return name, keys[0], score, 'unique_title'
        # Cooldown and mana have the same lettering for many heroes. Restrict
        # transfer to one unambiguous effect family under a known heading.
        match, confidence = self.prefixes.match(prefix(z))
        if match in ('cooldown', 'additional_levels'):
            subset = [k for k in keys if k.endswith('.'+match)]
            if len(subset) == 1:
                return name, subset[0], min(score, confidence), 'family'
        word, confidence = self.words.match(first_label(z, False), synthetic=True, candidates=list(LABELS))
        if word:
            subset = [k for k in keys if any(e['stat'] == LABELS[word]
                      for e in self.catalog.entries[k][2].get('effects', ()))]
            if len(subset) == 1:
                return name, subset[0], min(score, confidence), 'font'
        return name, '', score, 'title_only'

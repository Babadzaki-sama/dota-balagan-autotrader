"""Rebuild the compact descriptor bank from manually reviewed local shop frames."""
import numpy as np
from PIL import Image
from .geometry import locate, origin, CENTERS, TOP, BOTTOM
from .recognition import HERE, Catalog, descriptors, prefix

# In display order, including the separate line for a bundled penalty.
LABELS = {
    '150211': ('eldritch.attack_speed invoker.ghost_walk.self_speed_wex eldritch.damage '
               'invoker.e_m_p.cooldown eldritch.intelligence invoker.ghost_walk.cooldown '
               'invoker.ice_wall.damage_per_second_exort invoker.chaos_meteor.cooldown'),
    '160351': ('legion_commander.overwhelming_odds.bonus_attack_speed eldritch.movement_speed '
               'legion_commander.press_the_attack.bonus_move_speed legion_commander.moment_of_courage.lifesteal '
               'legion_commander.press_the_attack.hp_regen eldritch.shop_price_pct'),
    '162111': ('legion_commander.moment_of_courage.attack_damage eldritch.attack_speed '
               'legion_commander.overwhelming_odds.damage_per_creep eldritch.mana '
               'legion_commander.gladiators_unite.radius legion_commander.moment_of_courage.additional_levels'),
    '162127': ('legion_commander.gladiators_unite.bonus_damage_per_unit_kill eldritch.damage '
               'legion_commander.overwhelming_odds.cooldown eldritch.spell_amp_pct '
               'legion_commander.gladiators_unite.radius legion_commander.moment_of_courage.additional_levels'),
    '173028': ('invoker.chaos_meteor.cooldown eldritch.spell_amp_pct invoker.tornado.cooldown '
               'eldritch.agility invoker.alacrity.cooldown'),
    '195535': ('eldritch.damage oracle.false_promise.cooldown oracle.false_promise.delayed_heal_amplification '
               'eldritch.agility oracle.purifying_flames.heal_per_second oracle.purifying_flames.cooldown '
               'eldritch.spell_amp_pct eldritch.intelligence oracle.fate_s_edict.duration'),
    'lock 1': ('eldritch.intelligence souvenir.wheel_of_fortune.crit_multiplier '
               'souvenir.flameweaver_s_spark.efficacy_pct eldritch.movement_speed oracle.purifying_flames.heal_per_second'),
    'after6': ('legion_commander.press_the_attack.hp_regen legion_commander.moment_of_courage.attack_damage '
               'legion_commander.moment_of_courage.lifesteal legion_commander.outfight_them.armor'),
}


def samples():
    base = HERE.parent/'.dev'/'assets'
    return sorted((base/'screens').glob('*.png')) + sorted((base/'zones').glob('Screen lock *.png'))


def build():
    cat = Catalog()
    titles, effects, prefixes = [], [], []
    files = samples() + [HERE.parent/'.local/after6.png']
    for suffix, labels in LABELS.items():
        path = next((f for f in files if f.stem.endswith(suffix)), None)
        if not path or not path.is_file():
            raise FileNotFoundError(suffix)
        with Image.open(path) as im:
            a = np.asarray(im.convert('RGB'))
        dx, dy = origin(a)
        cards = []
        for center in CENTERS:
            x = center+dx
            c = a[TOP+dy:BOTTOM+dy, x-123:x+123]
            cards.extend((p, c[p.start:p.end]) for p in locate(c))
        for key, (p, z) in zip(labels.split(), cards, strict=True):
            red = key.startswith('eldritch.')
            assert red == (p.rarity == 'eldritch') and not p.partial, (suffix, p)
            title, body = descriptors(z, red)
            if not red:
                titles.append((cat.entries[key][0], title))
                prefixes.append((key.rsplit('.', 1)[-1], prefix(z)))
            elif key[9:] not in cat.eldritch:
                raise ValueError(key)
            effects.append((key, body))
    data = {}
    for group, rows in [('titles', titles), ('effects', effects), ('prefixes', prefixes)]:
        data[group+'_ids'] = np.array([k for k, _ in rows])
        for idx, field in enumerate(('w', 'h', 'v')):
            data[group+'_'+field] = np.array([v[idx] for _, v in rows])
    np.savez_compressed(HERE/'patterns.npz', **data)
    print(len(titles), len(effects), len(set(data['effects_ids'])))


if __name__ == '__main__':
    build()

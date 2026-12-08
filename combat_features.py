"""Shared combat encoding for training and inference."""
import itertools
import math
import numpy as np

WEAPONS = (None, 'ak47', 'm4a1', 'awp', 'pistol', 'usp', 'elite', 'p250',
           'fiveseven', 'deagle', 'nova', 'mag7', 'mp9', 'mp7', 'bizon',
           'scar20', 'm4a4', 'ssg08', 'tec9', 'xm1014', 'sawedoff',
           'mac10', 'galilar', 'sg553', 'knife')
WEAPON_INDEX = {w: i for i, w in enumerate(WEAPONS)}
ACTIONS = list(itertools.product(range(2), range(2), range(5), range(2),
                                 ('head', 'chest', 'abdomen')))
SCALARS = (
    ('hp',100.), ('armor',100.), ('visible_count',5.), ('crouch',1.),
    ('airborne',1.), ('standing',1.), ('speed',10.), ('shot_ready_ticks',1.),
    ('trigger_pressed',1.), ('ammo',1.), ('inaccuracy',.1),
    ('recoil_pitch',.2), ('recoil_yaw',.05), ('reloading',1.),
    ('target_distance',120.), ('target_yaw',math.pi),
)
PUNCH = ()
MAGAZINES = dict(zip(WEAPONS, (0,30,20,5,20,12,30,13,20,7,8,5,30,30,64,
                              20,30,10,18,7,7,30,35,30,0)))
FIRE_TICKS = dict(zip(WEAPONS, (0,6,6,88,9,11,8,9,9,14,53,51,5,5,5,
                               15,6,75,8,21,51,5,6,7,0)))
NORMALIZATION = dict(scalars=SCALARS, aim_punch=PUNCH, weapons=WEAPONS,
                     by_weapon={k:{str(w):v for w,v in table.items()} for k,table in
                                [('ammo',MAGAZINES),('shot_ready_ticks',FIRE_TICKS)]},
                     caps={}, clipping={'recoil_yaw':[-1.,1.]})
FEATURES = [k for k,_ in SCALARS] + ['aim_punch.'+k for k,_ in PUNCH]
FEATURES += ['visible_'+p for p in ('head','chest','abdomen')]
FEATURES += ['weapon:'+str(w) for w in WEAPONS]
DIM = len(FEATURES)


def encode(s, normalization=NORMALIZATION):
    values = []
    for k,scale in normalization['scalars']:
        raw = 0. if s[k] is None else float(s[k])
        if k in normalization.get('caps',{}):
            raw = min(raw,normalization['caps'][k])
        if k in normalization.get('by_weapon',{}):
            scale = normalization['by_weapon'][k][str(s['weapon'])]
        value = raw/scale if scale else 0.
        if normalization['clipping'] and k in normalization['clipping']:
            low,high = normalization['clipping'][k]
            value = min(high,max(low,value))
        values.append(value)
    values += [float(s['aim_punch'].get(k,0.))/scale
               for k,scale in normalization['aim_punch']]
    values += s['target_parts']
    values += [float(w==s['weapon']) for w in normalization['weapons']]
    return values


from navigation import angle
HEIGHTS = {"head":1.64,"chest":1.18,"abdomen":.88}
PARTS=("head","chest","abdomen")
def state(o):
    m = o['me']
    gun = m['weapons'][m['active_slot']]
    if gun is None:
        assert not m['alive'], 'Living duelist has no active weapon'
        gun = dict(id=None, shot_ready=0, trigger_state={'pressed': False}, ammo=0, reserve=0, inaccuracy=0.0, recoil_pitch=0.0, recoil_yaw=0.0, aim_punch={}, reload_until=None)
    enemy = min(o['visible'], key=lambda e: math.dist((m['x'], m['y'], m['z']), (e['x'], e['y'], e['z'])), default=None)
    values = dict(hp=m['hp'], armor=m['armor'], weapon=gun['id'], visible_count=len(o['visible']), crouch=m['crouch'], airborne=not m['grounded'], standing=m['grounded'] and (not m['crouch']), speed=math.sqrt(m['vx'] ** 2 + m['vy'] ** 2 + m['vz'] ** 2), shot_ready_ticks=max(0, gun['shot_ready'] - o['match_tick']), trigger_pressed=gun['trigger_state'].get('pressed', False), ammo=gun['ammo'], reserve=gun['reserve'], inaccuracy=gun['inaccuracy'], recoil_pitch=gun['recoil_pitch'], recoil_yaw=gun['recoil_yaw'], aim_punch=gun['aim_punch'], reloading=(gun['reload_until'] or 0) > o['match_tick'], switching=m['switch_until'] > o['match_tick'], target_visible=enemy is not None, target_distance=None, target_yaw=None, target_pitch=None, target_parts=[0, 0, 0])
    if enemy:
        dx, dy = (enemy['x'] - m['x'], enemy['y'] - m['y'])
        dz = enemy['z'] + HEIGHTS['chest'] * (0.6 if enemy['crouch'] else 1) - m['z'] - (0.95 if m['crouch'] else 1.62)
        values.update(target_distance=math.dist((m['x'], m['y'], m['z']), (enemy['x'], enemy['y'], enemy['z'])), target_yaw=angle(math.atan2(-dy, dx) - m['yaw']), target_pitch=math.atan2(dz, max(0.1, math.hypot(dx, dy))) - m['pitch'], target_parts=[int(p in enemy['parts']) for p in PARTS])
    return values

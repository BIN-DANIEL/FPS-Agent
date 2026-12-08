"""Legal per-seat observation (rsi-fps-5.5 contract) and per-seat event views.

Everything here works on an *ArenaView*: a dict in the shape of one public `frames.jsonl` row (the platform's own
authoritative frame format), plus a few keys the frames do not carry.  Using the platform format means the builder is
validated directly on recorded frames (validate/obs.py) and the Arena only needs an adapter (`view_from_arena`).

ArenaView (dict) -- keys used:
  match_tick, round_tick, round_index, phase ('buy'|'live'|'post'|'finished'), phase_end_tick, attack_team,
  round_wins [2], fuse_end_tick, period, overtime_number, win_target, buy_deadline_tick
  players[10]: platform player dicts (frames.jsonl format: x,y,z,yaw,pitch,vx,vy,vz,hp,armor,helmet,cash,alive,crouch,
      stamina, lean_offset, active_slot, ads_progress, sprinting, grounded, slots{primary,secondary,knife,kit},
      throwables[], grenades{smoke,frag,flash}, weapons[3] (dict|None), pickup_ready_tick, switch_until, throw_ready,
      blind_until, ammo, reload, recoil, walk, quiet, duck, zoom_level, shot_ready, movement_mode, ladder_id,
      climb_velocity, reattach_until, exit_target, stand_blocked, team, height ...)
  bomb: {id,state,carrier,site,position,planter,plant_progress,defuser,defuse_progress,defuse_duration}
  world_items: [{id, kind, position, ...}]
  audio_events: emitter list since the previous decision (platform audio_events format, see AUDIO section)
  smokes: [{position, radius, created, expires}]          (only used by the default visibility model)
 extra keys (not in frames; optional):
  loss_level [2]          own-team loss level index is reported      (default [1,1])
  receipts {seat: [...]}  own action/economy receipts since the last decision
  messages {team: [...]}  team messages since the last decision
  static                  the map dict (static.json['map']); needed for the first observation and zones
  vis [10] int bitmask    full mutual visibility (bit s of vis[i] => i sees s, incl. teammates; self bit set).
                          If absent it is built from `visible` args / `los`.
  world_item_visible [10] list of visible world item ids per seat (frames carry it); else computed with `los`
  los                     callable(p0, p1) -> bool  (static-world line of sight, e.g. Arena.los)

Public API
  build_observation(arena_view, seat, visible, first=False) -> dict
        visible = [(enemy_seat, parts)] for this seat (Arena.visible_enemies()[seat]); None -> taken from view['vis'].
        arena_view may also be the Arena object itself (then view_from_arena(arena) is used, cached per tick).
  event_views(event, world) -> {seat: True | dict(redacted) }   (absent seat = not delivered)
        world: EventWorld (or anything with .vis, .alive, .point_visible(seat, xyz), .projectile_visible(seat, id))
  sounds_for(view, seat, events=None) -> list of {type, direction, distance_band}
  bomb_view(view, seat), visible_world_items(view, seat)
  VisModel: default mutual-visibility / point-visibility model (55 deg / 45 deg cone + LOS + smoke)
  AudioEmitter: generates platform-style audio_events from successive player states and events (see docs/obs.md)

Rules were fitted against the `views` field of 26 public recordings (validate/obs.py prints the agreement numbers).
"""
import math

RULES_VERSION = 'rsi-fps-5.5'
HALF_H = math.radians(55.0)
HALF_V = math.radians(45.0)
EYE = {False: 1.62, True: 0.95}
BODY_H = {False: 1.8, True: 1.1}
BODY_FRACS = (0.9, 0.75, 0.55)          # head / chest / abdomen sample heights (fraction of body height)
BASE_KEYS = ('type', 'event_id', 'match_tick', 'round_index')


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ======================================================================================= event views
GLOBAL_EVENTS = {'kill', 'round_start', 'round_end', 'plant_complete', 'bomb_explode', 'defuse_complete', 'side_swap',
                 'match_end'}
TEAM_EVENTS = {'cash', 'item_create', 'buy', 'consume'}            # team of e['seat']
HIDDEN_EVENTS = {'item_destroy', 'kill_reward', 'economy_round_start', 'round_economy'}
SELF_EVENTS = {'flash': 'target', 'fault': 'seat'}
# whole event delivered to the actor and to every seat that sees the actor
ACTOR_EVENTS = {'draw', 'reload_commit', 'reload_finish', 'reload_cancel', 'pickup', 'plant_start', 'plant_cancel',
                'defuse_start', 'defuse_cancel', 'defuse_complete_detail', 'throw'}
# actor events delivered with some keys always removed
ACTOR_DROP_KEYS = {'reload_start': ('duration',)}
# component events: key groups unlocked by (a) actor visible (b) point visible (c) target visible (d) being the target
COMPONENTS = {
    'fire': dict(actor=('player', 'weapon', 'from', 'pellet'), point=('to', 'pellet'), point_key='to'),
    'drop': dict(actor=('player', 'item_id'), point=('position',), point_key='position'),
    'plant_complete_detail': dict(actor=('player', 'item_id', 'site'), point=('position', 'site'), point_key='position'),
    'bomb_explode_detail': dict(actor=(), point=('position',), point_key='position'),
}
PROJECTILE_EVENTS = {'bounce', 'detonate'}                          # delivered whole when the grenade/point is visible


class EventWorld:
    """Minimal visibility context for event_views.
    vis: list of 10 int bitmasks (bit s of vis[i] -> seat i sees seat s; self bit set), taken at the start of the event
         tick (i.e. before the event's own state change -- a lethal hit still counts the victim as visible).
    alive: list of 10 bool (same instant).
    point_fn(seat, xyz) -> bool : point inside the seat's view cone and not occluded (VisModel.point_visible).
    proj_fn(seat, item_id, xyz) -> bool : grenade visible (defaults to point_fn on its position).
    alive_post: list of 10 bool after the event tick (optional; used by component events such as a death drop)."""

    def __init__(self, vis, alive, point_fn=None, proj_fn=None, alive_post=None):
        self.vis = vis
        self.alive = alive
        self.alive_post = alive_post      # alive right after the event tick (a player killed this tick is no longer seen)
        self._point = point_fn
        self._proj = proj_fn

    def sees(self, seat, other):
        if other is None:
            return False
        return seat == other or bool((self.vis[seat] >> other) & 1)

    def point_visible(self, seat, p):
        if p is None or self._point is None or not self.alive[seat]:
            return False
        return bool(self._point(seat, p))

    def projectile_visible(self, seat, item_id, p):
        if self._proj is not None:
            return bool(self._proj(seat, item_id, p))
        return self.point_visible(seat, p)


def _redact(e, keys):
    out = {k: e[k] for k in BASE_KEYS if k in e}
    for k in keys:
        if k in e:
            out[k] = e[k]
    return out


def _full_or(e, keys):
    """True if `keys` (plus base) covers every key of the event, else the redacted dict."""
    if all(k in keys or k in BASE_KEYS or k == 'views' for k in e):
        return True
    return _redact(e, keys)


def event_views(e, world):
    """-> {seat: True | redacted dict}.  Seats not in the result do not receive the event."""
    t = e['type']
    out = {}
    if t in GLOBAL_EVENTS:
        return {s: True for s in range(10)}
    if t in HIDDEN_EVENTS:
        return {}
    if t in SELF_EVENTS:
        s = e.get(SELF_EVENTS[t])
        return {s: True} if s is not None else {}
    if t in TEAM_EVENTS or (t in ('drop', 'pickup') and 'seat' in e and 'player' not in e):
        team = e['seat'] // 5
        return {s: True for s in range(team * 5, team * 5 + 5)}
    if t in ACTOR_EVENTS or t in ACTOR_DROP_KEYS:
        a = e.get('player')
        drop = ACTOR_DROP_KEYS.get(t, ())
        for s in range(10):
            if s == a or (world.alive[s] and world.sees(s, a)):
                out[s] = _redact(e, [k for k in e if k not in drop and k != 'views']) if drop else True
        return out
    if t == 'hit':
        a, tg = e.get('player'), e.get('target')
        for s in range(10):
            keys = []
            alive = world.alive[s]
            if a is not None and (s == a or (alive and world.sees(s, a))):
                keys += ['player', 'kind']
            if tg is not None and (s == tg or s == a or (alive and world.sees(s, tg))):
                keys += ['target', 'part', 'kind']
            if tg is not None and s == tg:
                keys += ['amount', 'armor_absorbed', 'hp_damage']
            if keys:
                out[s] = _full_or(e, set(keys))
        return out
    if t in COMPONENTS:
        c = COMPONENTS[t]
        a = e.get('player')
        p = e.get(c['point_key'])
        a_post = world.alive_post[a] if (a is not None and world.alive_post is not None) else True
        for s in range(10):
            ka = a is not None and bool(c['actor']) and (s == a or (a_post and world.alive[s] and world.sees(s, a)))
            kp = p is not None and world.point_visible(s, p)
            if ka and (kp or not c['point']) or (kp and not c['actor']):
                out[s] = True              # every component unlocked -> the whole event (incl. e.g. fire.materials)
            elif ka or kp:
                out[s] = _redact(e, (c['actor'] if ka else ()) + (c['point'] if kp else ()))
        return out
    if t in PROJECTILE_EVENTS:
        a = e.get('player')
        for s in range(10):
            if world.projectile_visible(s, e.get('item_id'), e.get('position')):
                out[s] = True
        return out
    # unknown event type: conservative -> actor only
    a = e.get('player', e.get('seat'))
    return {a: True} if isinstance(a, int) else {}


def deliver_events(events, world_at, seat):
    """Events since the previous decision as seen by `seat` (list of full or redacted dicts, original order).
    world_at(event) -> EventWorld for the event's tick."""
    out = []
    for e in events:
        v = e.get('views')
        if v is None:
            v = event_views(e, world_at(e))
        x = v.get(seat, v.get(str(seat)))
        if x is True:
            out.append({k: e[k] for k in e if k != 'views'})
        elif isinstance(x, dict):
            out.append(x)
    return out


# ======================================================================================= visibility model
class VisModel:
    """Mutual visibility (incl. teammates, as in the frames' `visible` lists) and point visibility.
    los(p0, p1) -> bool static-world line of sight; smokes: list of (x, y, z, r) spheres (or None)."""

    def __init__(self, los, smokes=None, half_h=HALF_H, half_v=HALF_V):
        self.los = los
        self.smokes = smokes or []
        self.half_h, self.half_v = half_h, half_v

    @staticmethod
    def eye(p):
        return (p['x'], p['y'], p['z'] + EYE[bool(p.get('crouch'))])

    def in_cone(self, p, q):
        e = self.eye(p)
        dx, dy, dz = q[0] - e[0], q[1] - e[1], q[2] - e[2]
        dh = math.hypot(dx, dy)
        if dh < 1e-9 and abs(dz) < 1e-9:
            return True
        if abs(_wrap(math.atan2(-dy, dx) - p['yaw'])) > self.half_h:
            return False
        return abs(math.atan2(dz, dh) - p.get('pitch', 0.0)) <= self.half_v

    def _clear(self, a, b):
        if not self.los(a, b):
            return False
        for (sx, sy, sz, r) in self.smokes:
            d = [b[i] - a[i] for i in range(3)]
            L2 = sum(x * x for x in d)
            t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((sx - a[0]) * d[0] + (sy - a[1]) * d[1] + (sz - a[2]) * d[2]) / L2))
            c = [a[i] + d[i] * t for i in range(3)]
            if (c[0] - sx) ** 2 + (c[1] - sy) ** 2 + (c[2] - sz) ** 2 < r * r:
                return False
        return True

    def point_visible(self, p, q, backoff=0.03):
        """p: player dict, q: world point.  Point inside the 55/45 deg cone with a clear segment eye->point (the
        segment stops `backoff` metres short so surface points such as bullet impacts are not self-occluded)."""
        if not p.get('alive', True) or not self.in_cone(p, q):
            return False
        e = self.eye(p)
        d = [q[i] - e[i] for i in range(3)]
        n = math.sqrt(sum(x * x for x in d)) or 1.0
        q2 = [q[i] - backoff * d[i] / n for i in range(3)]
        return self._clear(e, q2)

    def parts(self, p, q):
        """visible parts of player q for viewer p ([] if not visible)."""
        if not p.get('alive', True) or not q.get('alive', True):
            return []
        if p.get('blind', False):
            return []
        h = BODY_H[bool(q.get('crouch'))]
        out = []
        e = self.eye(p)
        for frac, name in zip(BODY_FRACS, ('head', 'chest', 'abdomen')):
            tp = (q['x'], q['y'], q['z'] + h * frac)
            if self.in_cone(p, tp) and self._clear(e, tp):
                out.append(name)
        return out

    def mutual(self, players, blind=None):
        """-> (vis bitmasks [10], parts {(i, j): [...]}) over all pairs (teammates included)."""
        n = len(players)
        vis = [1 << i for i in range(n)]
        parts = {}
        for i, p in enumerate(players):
            if not p.get('alive', True) or (blind and blind[i]):
                continue
            for j, q in enumerate(players):
                if i == j:
                    continue
                pr = self.parts(p, q)
                if pr:
                    vis[i] |= 1 << j
                    parts[(i, j)] = pr
        return vis, parts


# ======================================================================================= sounds
NEAR, MID = 8.0, 20.0
CENTER_PAN = 0.25          # |pan| below this -> 'center'   (ASSUMPTION, not observable without training.jsonl)


def _pan(listener, pos):
    dx, dy = pos[0] - listener['x'], pos[1] - listener['y']
    dh = math.hypot(dx, dy)
    if dh < 1e-6:
        return 0.0
    yaw = listener['yaw']
    # right vector of forward (cos yaw, -sin yaw) in a z-up right-handed frame
    rx, ry = -math.sin(yaw), -math.cos(yaw)
    return (dx * rx + dy * ry) / dh


def _audible(a, listener, seat, los=None):
    """-> None (not heard) or (direction, distance_band)."""
    src = a.get('source')
    if a.get('local_only') and src != seat:
        return None
    if a.get('remote_only') and src == seat:
        return None
    if src == seat:
        return ('self', 'self')
    pos = a.get('position')
    if pos is None:
        return ('unknown', 'unknown')
    ear = (listener['x'], listener['y'], listener['z'] + EYE[bool(listener.get('crouch'))])
    d = math.dist(ear, pos)
    r = a.get('radius')
    if r is not None and d > r:
        return None
    occluded = False
    if a.get('occludable') and los is not None:
        tgt = (pos[0], pos[1], pos[2] + (a.get('target_height') or 0.0))
        occluded = not los(ear, tgt)
    if a.get('directional', True):
        pan = _pan(listener, pos)
        direction = 'center' if abs(pan) < CENTER_PAN else ('right' if pan > 0 else 'left')
    else:
        direction = 'unknown'
    if occluded:
        band = 'unknown'                 # filter-only cue keeps distance unknown (doc 5)
    else:
        band = 'near' if d < NEAR else ('mid' if d < MID else 'far')
    return (direction, band)


def sounds_for(view, seat, los=None):
    """Heard sounds for `seat` from view['audio_events'] (emitters accumulated since the previous decision).
    Banks of one physical sound (same kind/source/position) are merged."""
    me = view['players'][seat]
    if not me.get('alive', True):
        return []
    out, seen = [], set()
    for a in view.get('audio_events') or []:
        key = (a.get('kind'), a.get('source'), tuple(a['position']) if a.get('position') else None)
        if key in seen:
            continue
        seen.add(key)
        r = _audible(a, me, seat, los)
        if r is None:
            continue
        out.append(dict(type=a.get('kind') or 'unknown', direction=r[0], distance_band=r[1]))
    return out


# ======================================================================================= bomb / items
def _side(view, seat):
    return 'attack' if seat // 5 == view['attack_team'] else 'defend'


def bomb_view(view, seat, vis=None, point_visible=None):
    """Bomb record for `seat` (reproduces frames' bomb_views; see validate/obs.py for agreement).
    attack side: id/carrier/position/site always.  defend side: state/fuse only, plus id/carrier/position/site when the
    bomb (world/planted) or its carrier (held) is visible.  plant_progress only to the planter, defuse_* only to the
    defuser."""
    b = view.get('bomb') or {}
    st = b.get('state')
    fuse = view.get('fuse_end_tick', b.get('fuse_end_tick'))
    if st is None:
        return dict(state='unknown', fuse_end_tick=None)
    pos = b.get('position')
    if pos is None and st == 'held' and b.get('carrier') is not None:
        c = view['players'][b['carrier']]
        pos = (c['x'], c['y'], c['z'])          # held bomb: reported at the carrier's feet (frames bomb_views)
    full = dict(state=st, fuse_end_tick=fuse, id=b.get('id'), carrier=b.get('carrier'),
                position=[float(x) for x in pos] if pos is not None else None, site=b.get('site'))
    attack = _side(view, seat) == 'attack'
    known = attack
    if not known:
        if st == 'held':
            c = b.get('carrier')
            known = c is not None and vis is not None and bool((vis[seat] >> c) & 1) and c // 5 != seat // 5
        elif st in ('world', 'planted', 'defused', 'exploded') and b.get('position') is not None:
            known = bool(point_visible(seat, b['position'])) if point_visible else False
    if known:
        out = full
        if st == 'held' and not attack:
            pass
    else:
        hidden_state = st if st in ('planted', 'defused', 'exploded') else 'unknown'
        out = dict(state=hidden_state, fuse_end_tick=fuse if hidden_state != 'unknown' else None)
    if b.get('planter') == seat and b.get('plant_progress'):
        out['plant_progress'] = b['plant_progress']
    if b.get('defuser') == seat:
        out['defuse_progress'] = b.get('defuse_progress') or 0
        if b.get('defuse_duration') is not None:
            out['defuse_duration'] = b['defuse_duration']
    return out


def visible_world_items(view, seat, point_visible=None):
    ids = None
    wiv = view.get('world_item_visible')
    if wiv is not None:
        ids = set(wiv[seat])
    out = []
    for w in view.get('world_items') or []:
        if w.get('position') is None:
            continue
        if ids is not None:
            ok = w['id'] in ids
        else:
            ok = bool(point_visible and point_visible(seat, w['position']))
        if ok:
            out.append(dict(id=w['id'], kind=w['kind'], position=[float(c) for c in w['position']]))
    return out


# ======================================================================================= observation
MAP_EXCLUDE = ('render',)              # contract: no map.render in the policy input


def policy_map(static):
    return {k: v for k, v in static.items() if k not in MAP_EXCLUDE}


def _zone(static, p):
    lm = (static or {}).get('route_landmarks') or {}
    if not lm:
        lm = {s['id']: s['center'] for s in (static or {}).get('sites') or []}
    if not lm:
        return ''
    return min(lm, key=lambda k: (lm[k][0] - p['x']) ** 2 + (lm[k][1] - p['y']) ** 2 + (lm[k][2] - p['z']) ** 2)


GRENADE_KIND = {'smoke': 'smoke', 'frag': 'frag', 'flash': 'flash'}


def _equipment(p):
    if not p.get('alive', True):
        return []
    eq = []
    for w in p.get('weapons') or []:
        if w and w.get('id') and w['id'] != 'knife':
            eq.append(w['id'])
    eq += [t for t in p.get('throwables') or [] if isinstance(t, str)]
    if (p.get('armor') or 0) > 0:
        eq.append('armor')
    if p.get('helmet'):
        eq.append('helmet')
    if (p.get('slots') or {}).get('kit'):
        eq.append('defusekit')
    return eq


def _num(v, d=0.0):
    if callable(v):
        v = v()
    if v is None or isinstance(v, str):
        return d
    try:
        x = float(v)
    except (TypeError, ValueError):
        return d
    return x if math.isfinite(x) else d


def _int(v, d=0):
    return int(round(_num(v, d)))


WEAPON_KEYS = ('id', 'ammo', 'reserve', 'shot_ready', 'reload_until', 'recoil_pitch', 'recoil_yaw', 'shots', 'last_shot',
               'item_id', 'aim_punch', 'inaccuracy', 'trigger_state', 'reload_state')


def _weapon(w, tick):
    if not w:
        return None
    o = {k: w.get(k) for k in WEAPON_KEYS if k in w}
    for k in ('ammo', 'reserve', 'shot_ready', 'recoil_pitch', 'recoil_yaw', 'shots'):
        o[k] = _num(o.get(k))
    for k in ('reload_until', 'last_shot'):
        o[k] = None if o.get(k) is None else int(o[k])
    o['item_id'] = str(o.get('item_id') or '')
    o['last_update_tick'] = float(tick)          # ASSUMPTION: not in public frames
    return o


def build_me(view, seat):
    p = view['players'][seat]
    tick = view['match_tick']
    b = view.get('bomb') or {}
    slots = p.get('slots') or {}
    gr = p.get('grenades') or {}
    bl = p.get('blind_until') or 0
    me = dict(
        x=_num(p['x']), y=_num(p['y']), z=_num(p['z']), yaw=_num(p['yaw']), pitch=_num(p['pitch']),
        hp=max(0.0, min(100.0, _num(p.get('hp')))), armor=max(0.0, min(100.0, _num(p.get('armor')))),
        helmet=bool(p.get('helmet')), cash=max(0.0, min(16000.0, _num(p.get('cash')))), alive=bool(p.get('alive')),
        crouch=bool(p.get('crouch')), vx=_num(p.get('vx')), vy=_num(p.get('vy')), vz=_num(p.get('vz')),
        ammo=max(0, _int(p.get('ammo'))), reload=_num(p.get('reload')), recoil=_num(p.get('recoil')),
        stamina=max(0.0, min(100.0, _num(p.get('stamina'), 100.0))), lean_offset=_num(p.get('lean_offset')),
        active_slot=_int(p.get('active_slot'), 1), ads_progress=max(0.0, min(1.0, _num(p.get('ads_progress')))),
        sprinting=bool(p.get('sprinting')), grounded=bool(p.get('grounded', True)),
        slots=dict(primary=slots.get('primary'), secondary=slots.get('secondary'), kit=slots.get('kit')),
        throwables=[str(t) for t in p.get('throwables') or []],
        weapons=[_weapon(w, tick) for w in (list(p.get('weapons') or []) + [None, None, None])[:3]],
        pickup_ready_tick=max(0, _int(p.get('pickup_ready_tick'))), switch_until=max(0, _int(p.get('switch_until'))),
        throw_ready=max(0, _int(p.get('throw_ready'))),
        throwable_kinds=[GRENADE_KIND[k] for k in ('smoke', 'frag', 'flash') if (gr.get(k) or 0) > 0],
        blind_ticks=max(0, _int(bl) - tick),
        weapon_status=p.get('weapon_status') if isinstance(p.get('weapon_status'), list) else None,
        carrying_bomb=b.get('carrier') == seat and b.get('state') == 'held',
        has_kit=bool(slots.get('kit')),
        movement_mode=p.get('movement_mode') or 'ground', ladder_id=p.get('ladder_id'),
        climb_velocity=_num(p.get('climb_velocity')), reattach_until=max(0, _int(p.get('reattach_until'))),
        exit_target=list(p['exit_target']) if p.get('exit_target') else None,
        stand_blocked=bool(p.get('stand_blocked')),
        # current-contract additions (doc section 5), absent from the legacy JSON schema
        walk=bool(p.get('walk')), quiet=bool(p.get('quiet')), duck=bool(p.get('duck')),
        zoom_level=_int(p.get('zoom_level')), shot_ready=_int(p.get('shot_ready')),
    )
    if me['movement_mode'] not in ('ground', 'air', 'ladder', 'ladder_exit'):
        me['movement_mode'] = 'ground'
    return me


def _enemy_entry(q, seat_q, parts):
    w = None
    ws = q.get('weapons') or []
    a = q.get('active_slot')
    if a is not None and 0 <= a < len(ws) and ws[a]:
        w = ws[a].get('id')
    w = q.get('weapon_id', w)
    return dict(seat=seat_q, team=seat_q // 5, x=_num(q['x']), y=_num(q['y']), z=_num(q['z']), yaw=_num(q['yaw']),
                pitch=_num(q['pitch']), crouch=bool(q.get('crouch')), weapon=w,
                movement_mode=q.get('movement_mode') or 'ground', climb_velocity=_num(q.get('climb_velocity')),
                lean=_num(q.get('lean_offset')), parts=list(parts or ['chest']))


def build_observation(arena_view, seat, visible=None, first=False):
    """Legal observation dict for `seat`.
    arena_view: ArenaView dict (see module doc) or the Arena itself.   seat: int or an object with .seat.
    visible: [(enemy_seat, parts)] (enemies only); None -> from arena_view['vis'] with parts ['head','chest','abdomen'].
    first: include the static `map` (first callback of the match)."""
    if not isinstance(arena_view, dict):
        arena_view = view_from_arena(arena_view)
    if not isinstance(seat, int):
        seat = seat.seat
    v = arena_view
    P = v['players']
    me_p = P[seat]
    team = seat // 5
    tick = int(v['match_tick'])
    static = v.get('static') or {}
    los = v.get('los')
    if visible is None:
        vm = v.get('vis')
        visible = []
        if vm is not None and me_p.get('alive', True):
            visible = [(s, ['head', 'chest', 'abdomen']) for s in range(10)
                       if s // 5 != team and (vm[seat] >> s) & 1 and P[s].get('alive', True)]
    pv = None
    if los is not None:
        model = VisModel(los, [(s['position'][0], s['position'][1], s['position'][2], s.get('radius', 4.5))
                               for s in v.get('smokes') or [] if s.get('position')])
        pv = lambda s, q: model.point_visible(P[s], q)
    vis = v.get('vis')
    alive = [sum(1 for s in range(t * 5, t * 5 + 5) if P[s].get('alive')) for t in (0, 1)]
    ll = v.get('loss_level') or [1, 1]
    o = dict(
        rules_version=RULES_VERSION, match_tick=tick, round_index=int(v['round_index']),
        round_tick=max(0, int(v.get('round_tick', 0))), phase=v['phase'] if v['phase'] in ('buy', 'live', 'post', 'finished') else 'buy',
        phase_remaining_ticks=max(0, int(round((v.get('phase_end_tick') or tick) - tick))),
        seat=seat, team=team, side=_side(v, seat), role=0,
        round_wins=[int(x) for x in v.get('round_wins', [0, 0])], alive_by_team=alive,
        me=build_me(v, seat),
        teammates=[dict(seat=s, alive=bool(P[s].get('alive')), cash=max(0.0, _num(P[s].get('cash'))),
                        zone=_zone(static, P[s]), equipment=_equipment(P[s]))
                   for s in range(team * 5, team * 5 + 5) if s != seat],
        visible=[_enemy_entry(P[s], s, parts) for s, parts in visible],
        sounds=sounds_for(v, seat, los),
        heard=[],
        bomb=bomb_view(v, seat, vis, pv),
        world_items=visible_world_items(v, seat, pv) if me_p.get('alive', True) else [],
        map_id=static.get('id') or v.get('map_id', ''),
        static_schema_hash=v.get('static_schema_hash', 'current'),
        messages=list((v.get('messages') or {}).get(team, [])),
        receipts=list((v.get('receipts') or {}).get(seat, [])),
        decider=True,
        attack_team=int(v['attack_team']),
        # current-contract top-level additions (doc section 5)
        period=v.get('period', 'regulation'), overtime_number=int(v.get('overtime_number', 0)),
        win_target=int(v.get('win_target', 13)), buy_deadline_tick=int(v.get('buy_deadline_tick', 1860)),
        loss_level=int(ll[team]),
    )
    if first and static:
        o['map'] = policy_map(static)
    return o


# ======================================================================================= Arena adapter
def _player_dict(arena, p):
    ps = p.ps
    ws = p.ws
    w = ws.weapon() if hasattr(ws, 'weapon') else None
    tick = arena.tick
    nades = getattr(p, 'nades', {}) or {}
    gmap = {'smokegrenade': 'smoke', 'hegrenade': 'frag', 'flashbang': 'flash'}
    gr = {'smoke': 0, 'frag': 0, 'flash': 0}
    for k, n in nades.items():
        if k in gmap:
            gr[gmap[k]] += n
    throwables = [k for k, n in nades.items() for _ in range(int(n))]
    slots = [s for s in ws.slots]
    return dict(
        seat=p.seat, team=p.team, x=ps.x, y=ps.y, z=ps.z, yaw=ps.yaw, pitch=ps.pitch, vx=ps.vx, vy=ps.vy, vz=ps.vz,
        hp=_num(p.hp), armor=_num(p.armor), helmet=p.helmet, cash=p.cash, alive=p.alive, crouch=ps.crouch,
        grounded=ps.grounded, stamina=getattr(ps, 'stamina', 100.0), lean_offset=getattr(ps, 'lean_offset', 0.0),
        active_slot=ws.active, ads_progress=getattr(ws, 'ads_progress', 0.0), sprinting=getattr(ps, 'sprinting', False),
        slots=dict(primary=slots[0].item_id if slots[0] else None, secondary=slots[1].item_id if slots[1] else None,
                   knife=slots[2].item_id if slots[2] else None, kit=getattr(p, 'kit_item', None) if p.kit else None),
        throwables=throwables, grenades=gr,
        weapons=[s.state(tick) if s else None for s in slots],
        pickup_ready_tick=p.pickup_ready_tick, switch_until=getattr(ws, 'switch_until', 0),
        throw_ready=getattr(p, 'throw_ready', 0), blind_until=getattr(p, 'blind_until', 0),
        ammo=(w.ammo if w else 0), reload=getattr(w, 'reload_progress', 0.0) if w else 0.0, recoil=0.0,
        walk=bool(p.held.get('walk')), quiet=bool(p.held.get('walk')), duck=bool(p.held.get('crouch') or p.held.get('duck')),
        zoom_level=getattr(ws, 'zoom_level', 0), shot_ready=(w.shot_ready if w else 0),
        movement_mode=ps.movement_mode, ladder_id=ps.ladder_id, climb_velocity=getattr(ps, 'climb_velocity', 0.0),
        reattach_until=ps.reattach_until, exit_target=getattr(ps, 'exit_target', None), stand_blocked=ps.stand_blocked,
        weapon_id=(w.id if w else None), height=ps.height, step_distance=ps.step_distance,
    )


_VIEW_CACHE = {}


def _phase_end(arena):
    for k in ('phase_end_tick',):
        v = getattr(arena, k, None)
        if v is not None:
            return v
    ph = arena.phase
    if ph == 'buy':
        return getattr(arena, 'round_start_tick', 0) + 360
    if ph == 'live':
        b = arena.bomb or {}
        return b.get('fuse_end') or getattr(arena, 'live_end', arena.tick)
    if ph == 'post':
        return getattr(arena, 'post_end', None) or arena.tick
    return arena.tick


def view_from_arena(arena):
    """ArenaView from the coordinator's Arena (best effort; attribute names follow fpssim/arena.py as of this writing).
    Cached per (id(arena), tick)."""
    key = (id(arena), arena.tick, getattr(arena, 'event_serial', 0))
    c = _VIEW_CACHE.get('v')
    if c is not None and c[0] == key:
        return c[1]
    b = arena.bomb or {}
    v = dict(
        match_tick=arena.tick, round_tick=arena.tick - getattr(arena, 'round_start_tick', 0),
        round_index=max(0, arena.round_index), phase=arena.phase, phase_end_tick=_phase_end(arena),
        attack_team=arena.attack_team, round_wins=list(arena.round_wins), fuse_end_tick=b.get('fuse_end'),
        period=getattr(arena, 'period', 'regulation'), overtime_number=getattr(arena, 'overtime_number', 0),
        win_target=getattr(arena, 'win_target', 13), buy_deadline_tick=getattr(arena, 'buy_deadline_tick', 1860),
        loss_level=list(getattr(arena, 'loss_level', [1, 1])),
        players=[_player_dict(arena, p) for p in arena.players],
        bomb=dict(id=b.get('id'), state=b.get('state'), carrier=b.get('carrier'), site=b.get('site'),
                  position=list(b['position']) if b.get('position') is not None else None, planter=b.get('planter'),
                  plant_progress=b.get('plant_progress', 0), defuser=b.get('defuser'),
                  defuse_progress=b.get('defuse_progress', 0), defuse_duration=b.get('defuse_duration')),
        world_items=[dict(id=i['id'], kind=i['kind'], position=list(i['position']))
                     for i in (getattr(arena, 'world_items', None) or []) if i.get('position') is not None],
        smokes=[dict(position=list(s['position']), radius=s.get('radius', 4.5))
                for s in (getattr(arena, 'smokes_view', None) or []) if s.get('position') is not None],
        audio_events=list(getattr(arena, 'audio_events', None) or []),
        receipts={p.seat: list(p.receipts) for p in arena.players},
        messages=getattr(arena, 'team_messages', {}),
        static=arena.static, los=arena.los,
    )
    vis = getattr(arena, 'vis_mask', None)
    if vis is not None:
        v['vis'] = vis
    _VIEW_CACHE['v'] = (key, v)
    return v


# ======================================================================================= audio emission
class AudioEmitter:
    """Platform-style audio_events from successive player states (fitted on the public frames; docs/obs.md).
    Call step(prev_players, players, events, tick) once per physics tick; collect .flush() at each decision."""
    FOOT_INTERVAL = 1.85        # cs2-web CS2_STEP_INTERVAL; platform step_distance cadence (validate/obs.py --audio)
    RUN_SPEED = 2.5             # below -> silent (cs2-web CS2_RUN_SPEED_THRESHOLD)
    SOFT_LAND, HARD_LAND = -1.5, -5.2

    def __init__(self):
        self.buf = []
        self.last_step = {}

    def _ev(self, kind, pos, src, radius, level, curve='power', exponent=1.4, local_only=False, remote_only=False,
            directional=True, occludable=True, target_height=0.5, horizontal=False):
        self.buf.append(dict(kind=kind, position=list(pos) if pos is not None else None, source=src, curve=curve,
                             level=level, radius=radius, exponent=exponent, slope=0.0, local_only=local_only,
                             remote_only=remote_only, directional=directional, horizontal=horizontal,
                             occludable=occludable, target_height=target_height))

    def step(self, prev, cur, events=(), tick=0):
        for s, (a, b) in enumerate(zip(prev, cur)):
            if not b.get('alive'):
                continue
            pos = (b['x'], b['y'], b['z'])
            sd = b.get('step_distance', 0.0)
            last = self.last_step.get(s, sd)
            speed = math.hypot(b.get('vx', 0.0), b.get('vy', 0.0))
            silent = b.get('crouch') or b.get('walk') or speed < self.RUN_SPEED
            if b.get('grounded') and not silent:
                if sd - last >= self.FOOT_INTERVAL or sd < last:
                    # one physical step = a remote copy (others; directional, occludable) + a local copy (self only)
                    self._ev('footstep', pos, s, 25.0, 0.28, exponent=1.5, remote_only=True, target_height=0.9)
                    self._ev('footstep', pos, s, 25.0, 0.28, exponent=1.5, local_only=True, directional=False,
                             occludable=False, target_height=0.0)
                    self.last_step[s] = sd
            else:
                self.last_step[s] = sd
            if a.get('grounded') and not b.get('grounded') and b.get('vz', 0.0) > 1.5:
                self._ev('jump', pos, s, 16.0, 0.18, exponent=1.6, occludable=False, target_height=0.0)
            if not a.get('grounded') and b.get('grounded') and a.get('vz', 0.0) <= self.SOFT_LAND:
                hard = a.get('vz', 0.0) <= self.HARD_LAND
                self._ev('land_hard' if hard else 'land_soft', pos, s, 30.0 if hard else 25.0, 0.3825 if hard else 0.45)
        glob = {'plant_start': 'bomb_plant', 'plant_complete': 'bomb_planted', 'defuse_start': 'bomb_defuse_start',
                'defuse_complete': 'bomb_defused', 'bomb_explode': 'bomb_exploded', 'throw': 'grenade_thrown'}
        for e in events:
            t = e.get('type')
            if t == 'fire' and e.get('pellet', 0) == 0:
                p = cur[e['player']]
                self._ev('gunshot', (p['x'], p['y'], p['z']), e['player'], None, 0.7, curve='shot', exponent=1.0,
                         occludable=False, target_height=0.0, horizontal=True)
            elif t == 'draw':
                p = cur[e['player']]
                self._ev('draw', (p['x'], p['y'], p['z']), e['player'], None, 0.68, curve='constant', local_only=True,
                         directional=False, occludable=False, target_height=0.0)
            elif t == 'reload_start':
                p = cur[e['player']]
                self._ev('reload', (p['x'], p['y'], p['z']), e['player'], None, 0.66, curve='constant', local_only=True,
                         directional=False, occludable=False, target_height=0.0)
            elif t == 'bounce':
                self._ev('grenade_bounce', e.get('position'), None, None, 0.5, curve='inverse', exponent=1.0,
                         directional=False, occludable=False, target_height=0.0)
            elif t in glob:
                self._ev(glob[t], None, None, None, 0.65, curve='constant', directional=False, occludable=False,
                         target_height=0.0)

    def bomb_beep(self, pos, fast=False):
        self._ev('bomb_beep_fast' if fast else 'bomb_beep', pos, None, None, 0.65, curve='inverse', exponent=1.0,
                 directional=False, occludable=False, target_height=0.0)

    def flush(self):
        out, self.buf = self.buf, []
        return out

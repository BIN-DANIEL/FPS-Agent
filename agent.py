"""Four combat policies and the preserved single-step preaim policy."""
import gc
from model_config import MODEL_CONFIG
import math
from pathlib import Path
import numpy as np
from navigation import Player as NavigationPlayer, angle, clip, MOVE_VECTORS
from preaim_features import build_features, MAPS
from preaim_sound_features import SoundFeatures
from preaim_goal_features import GoalFeatures
from combat_features import state, encode, ACTIONS


class Player(NavigationPlayer):
    def __init__(self, weights, design):
        with np.load(weights/'q_table_1_over_j_200epochs.npz', allow_pickle=False) as z:
            q, seen = z['q'], z['seen']
        with np.load(weights/'preaim_single_step_sound.npz', allow_pickle=False) as z:
            preaim = dict(z)
        super().__init__(q, seen, preaim)
        self.design = design
        self.models = {}
        self.context = None
        self.last_ob_tick = None
        self.enemy_position = None
        self.enemy_tick = None
        self.sound = SoundFeatures()
        self.sound_vector = None
        self.previous_spread = None
        self.previous_weapon = None
        self.combat_vector = None
        self.current_state = None

    def act(self, o):
        tick = o['match_tick']
        context = (o['seat'], o['round_index'])
        reset = context != self.context or (self.last_ob_tick is not None and tick < self.last_ob_tick)
        if reset:
            self.enemy_position = self.enemy_tick = None
            self.previous_spread = self.previous_weapon = None
            self.sound = SoundFeatures()
        self.context = context
        if reset or tick != self.last_ob_tick or self.sound_vector is None:
            self.sound_vector = self.sound.update(o)
            m = o['me']
            if o['visible'] and not m['blind_ticks'] and m['alive']:
                e = min(o['visible'], key=lambda v: math.dist(
                    (m['x'],m['y'],m['z']), (v['x'],v['y'],v['z'])))
                self.enemy_position = [e['x'],e['y'],e['z']]
                self.enemy_tick = tick
            gun = m['weapons'][m['active_slot']]
            self.combat_vector = None
            if gun and gun['id'] in self.models:
                self.current_state = state(o)
                spec = self.design['combat_metadata'][gun['id']]
                norm = spec.get('base_normalization', spec.get('normalization'))
                vector = encode(self.current_state, norm)
                if 'trunk_0_weight' in self.models[gun['id']]:
                    spread = vector[10]
                    delta = (spread-self.previous_spread if self.previous_spread is not None
                             and self.previous_weapon == gun['id'] else 0.)
                    vector.append(delta)
                self.previous_spread = vector[10]
                self.previous_weapon = gun['id']
                self.combat_vector = np.asarray(vector, dtype=np.float32)
            else:
                self.previous_spread = self.previous_weapon = None
        self.last_ob_tick = tick
        return super().act(o)



    def preaim_yaw(self, o, goal):
        m = o['me']
        pos = [m['x'],m['y'],m['z']]
        if self.navigation_goal != goal or self.goal_features_goal != goal:
            self.navigation_goal = list(goal)
            self.goal_features_goal = list(goal)
            self.goal_features = GoalFeatures(self.map_data, goal)
        waypoint = next((pt for pt in self.path if math.dist(pos[:2],pt[:2]) >= 1), goal)
        direction = math.atan2(-(waypoint[1]-m['y']),waypoint[0]-m['x'])
        damaged = int(any(b < a for a,b in zip(self.hp_window,list(self.hp_window)[1:])))
        memory = {'valid': self.enemy_position is not None}
        if memory['valid']:
            dx,dy = self.enemy_position[0]-m['x'],self.enemy_position[1]-m['y']
            memory.update(distance=math.dist(pos,self.enemy_position),
                          relative_yaw=angle(math.atan2(-dy,dx)-m['yaw']),
                          age_ticks=o['match_tick']-self.enemy_tick)
        st = dict(map_id=self.map_id,enemy_memory=memory,
                  features=pos+[math.sin(m['yaw']),math.cos(m['yaw']),math.sin(direction),math.cos(direction),damaged],
                  goal_features=self.goal_features(pos,m['yaw']))
        x = np.asarray(build_features(st,self.map_id,o['side'])+self.sound_vector,dtype=np.float32)
        idx = MAPS.index(self.map_id)
        lo,hi = self.preaim['xyz_min'][idx],self.preaim['xyz_max'][idx]
        span = hi-lo
        x[:3] = 2*(x[:3]-lo)/np.where(span == 0,1,span)-1
        x[np.flatnonzero(span == 0)] = 0
        self.last_preaim_input = x.copy()
        h = np.maximum(x@self.preaim['w1']+self.preaim['b1'],0)
        h = np.maximum(h@self.preaim['w2']+self.preaim['b2'],0)
        scores = h@self.preaim['w3']+self.preaim['b3']
        return float(self.preaim['yaw_rates'][int(scores.argmax())])


_player = None


def init(context):
    global _player
    gc.disable()
    design = MODEL_CONFIG
    _player = Player(Path(context['weights_dir'])/'weights', design)


def act(observation):
    return _player.act(observation)

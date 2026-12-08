"""Q-table combat with DQN navigation view control."""
import math
import gc
import random
import heapq
from pathlib import Path
from collections import deque

import numpy as np
from preaim_goal_features import GoalFeatures


MOVE_VECTORS = ((0.0, 0.0), (0.0, 1.0), (0.0, -1.0),
                (1.0, 0.0), (-1.0, 0.0))
DIST_CUTS = {
    "dust2-cs2-v54": (25.0, 40.0),
    "mirage-cs2-v54": (30.0, 50.0),
    "borgo-r3-v54": (53.0, 72.0),
    "molo-r3-v54": (50.0, 90.0),
    "nevaio-r3-v54": (55.0, 80.0),
}
RIFLES = {"ak47", "m4a1", "m4a4", "galilar"}
SMGS = {"mp9"}
PISTOLS = {"pistol", "usp", "elite", "p250", "fiveseven", "deagle", "tec9"}
PREAIM_MAPS = (
    "dust2-cs2-v54", "mirage-cs2-v54", "borgo-r3-v54",
    "molo-r3-v54", "nevaio-r3-v54",
)
COMBAT_GRACE_TICKS = 18  # 60Hz下为0.3秒。
MAGAZINE_CAPACITY = {
    "ak47": 30, "m4a1": 20, "awp": 5, "pistol": 20, "usp": 12,
    "elite": 30, "p250": 13, "fiveseven": 20, "deagle": 7,
    "nova": 8, "mag7": 5, "mp9": 30, "mp7": 30, "bizon": 64,
    "scar20": 20, "m4a4": 30, "ssg08": 10, "tec9": 18,
    "xm1014": 7, "sawedoff": 7, "mac10": 30, "galilar": 35,
    "sg553": 30, "knife": 0,
}


def clip(value):
    return max(-1.0, min(1.0, value))


def distance(a, b):
    return math.sqrt(sum((x - y)**2 for x, y in zip(a, b)))


def angle(value):
    return (value + math.pi) % (2 * math.pi) - math.pi


def encode_state(o):
    m = o["me"]
    enemy = min(o["visible"], key=lambda e:
                (e["x"] - m["x"]) ** 2 + (e["y"] - m["y"]) ** 2)
    dist = math.dist((m["x"], m["y"], m["z"]),
                     (enemy["x"], enemy["y"], enemy["z"]))
    yaw = abs(math.degrees(angle(math.atan2(-(enemy["y"] - m["y"]),
                                            enemy["x"] - m["x"]) - m["yaw"])))
    gun = m["weapons"][0] or m["weapons"][1]
    weapon = gun["id"] if gun else None
    w = 0 if weapon in RIFLES else 1 if weapon in SMGS else 2
    cuts = DIST_CUTS.get(o.get("map_id") or (o.get("map") or {}).get("id"),
                         (45.0, 70.0))
    d = sum(dist >= c for c in cuts)
    a = sum(yaw >= c for c in (10.0, 35.0))
    hp = sum(m["hp"] >= c for c in (40.0, 70.0))
    ar = int(m["armor"] >= 50.0)
    n = int(len(o["visible"]) > 1)
    cr = int(bool(m["crouch"]))
    return d * 216 + a * 72 + hp * 24 + ar * 12 + w * 4 + n * 2 + cr


class Player:
    def __init__(self, q=None, seen=None, preaim=None):
        self.q, self.seen = q, seen
        self.nodes, self.edges, self.sites = {}, {}, []
        self.pending_map = None
        self.map_data, self.map_id = None, None
        self.preaim = preaim
        self.goal_features, self.goal_features_goal = None, None
        self.navigation_goal = None
        self.hp_window = deque(maxlen=7)
        self.view_until, self.view_action = -1, 0.0
        self.preaim_path, self.preaim_goal = [], None
        self.path, self.goal = [], None
        self.round = None
        self.last_position, self.stuck = None, 0
        self.anchor, self.anchor_tick = None, 0
        self.escape_until, self.escape_yaw, self.escapes = 0, 0.0, 0
        self.combat_memory = None

    def load_map(self, row):
        self.map_data, self.map_id = row, row["id"]
        self.sites = row["sites"]
        self.nodes = {n["id"]: n["position"]
                      for n in row["nav"]["nodes"]}
        self.edges = {key: [] for key in self.nodes}
        for edge in row["nav"]["edges"]:
            if edge["kind"] != "ladder":
                self.edges[edge["from"]].append(edge["to"])
                if edge["kind"] == "walk":
                    self.edges[edge["to"]].append(edge["from"])

    def route(self, start, goal):
        # 寻路终点同步给预瞄。
        self.navigation_goal = list(goal)
        self.view_until = -1
        if self.map_data is not None:
            self.goal_features = GoalFeatures(self.map_data, goal)
            self.goal_features_goal = list(goal)
        if not self.nodes:
            return [goal]
        first = min(self.nodes,
                    key=lambda k: distance(start, self.nodes[k]))
        last = min(self.nodes,
                   key=lambda k: distance(goal, self.nodes[k]))
        target = self.nodes[last]
        costs, parent = {first: 0.0}, {first: None}
        queue = [(distance(self.nodes[first], target), 0, 0.0, first)]
        sequence = 0
        while queue:
            _, _, cost, here = heapq.heappop(queue)
            if cost != costs[here]:
                continue
            if here == last:
                break
            for there in self.edges[here]:
                next_cost = cost + distance(self.nodes[here], self.nodes[there])
                if next_cost < costs.get(there, math.inf):
                    costs[there] = next_cost
                    parent[there] = here
                    sequence += 1
                    estimate = next_cost + distance(self.nodes[there], target)
                    heapq.heappush(queue, (estimate, sequence, next_cost, there))
        if last not in parent:
            return [goal]
        path, cursor = [goal], last
        while cursor is not None:
            path.append(self.nodes[cursor])
            cursor = parent[cursor]
        return list(reversed(path))

    def buy(self, o):
        m = o["me"]
        if (o["side"] == "defend" and not m["has_kit"]
                and m["cash"] >= 400):
            return {"buy": "defusekit"}
        rifle = "ak47" if o["side"] == "attack" else "m4a1"
        price = 2700 if o["side"] == "attack" else 2900
        if m["weapons"][0] is None and m["cash"] >= price:
            return {"buy": rifle}
        if m["armor"] < 50 and m["cash"] >= 650:
            return {"buy": "armor"}
        return {}

    def combat(self, o, action, gun):
        m = o["me"]
        enemy = min(o["visible"], key=lambda e:
                    (e["x"]-m["x"])**2 + (e["y"]-m["y"])**2)
        dx, dy = enemy["x"]-m["x"], enemy["y"]-m["y"]
        heights = {"head": 1.64, "chest": 1.18, "abdomen": 0.88}
        part = next((p for p in ("chest", "head", "abdomen")
                     if p in enemy["parts"]), "chest")
        height = heights[part] * (0.6 if enemy["crouch"] else 1.0)
        eye = 0.95 if m["crouch"] else 1.62
        dz = enemy["z"] + height - m["z"] - eye
        punch = gun.get("aim_punch", {}) if gun else {}
        yaw = angle(math.atan2(-dy, dx) - m["yaw"]
                    - 2 * punch.get("yaw", 0.0))
        pitch = math.atan2(dz, max(0.1, math.hypot(dx, dy)))
        pitch -= m["pitch"] + 2 * punch.get("pitch", 0.0)
        ready = bool(gun and gun["ammo"]
                     and not gun["reload_until"])
        if gun and gun["id"] in PISTOLS:
            # 松开扳机，等冷却结束再扣动。
            ready = (ready and not gun["trigger_state"].get("pressed", False)
                     and o["match_tick"] >= gun["shot_ready"]
                     and o["match_tick"] >= (m.get("switch_until") or 0))
        state = encode_state(o)
        scores = self.q[state] if self.seen[state] else (0.0,) * 20
        best = max(scores)
        choice = random.choice([i for i, value in enumerate(scores) if value == best])
        fire, crouch, move = choice // 10, choice // 5 % 2, choice % 5
        forward, right = MOVE_VECTORS[move]
        self.combat_memory = (
            o["match_tick"], (enemy["x"], enemy["y"], enemy["z"] + height),
            forward, right, bool(crouch),
        )
        action.update(yaw_rate=clip(yaw / 0.15),
                      pitch_rate=clip(pitch / 0.1),
                      move_forward=forward, move_right=right,
                      crouch=bool(crouch),
                      fire=bool(fire and ready and abs(yaw) < 0.04
                                and abs(pitch) < 0.04))
        return action

    def preaim_yaw(self, o, goal):
        tick = o["match_tick"]
        if self.navigation_goal != goal:
            self.navigation_goal = list(goal)
            self.goal_features = GoalFeatures(self.map_data, goal)
            self.goal_features_goal = list(goal)
            self.view_until = -1
        goal = self.navigation_goal
        if tick < self.view_until:
            return self.view_action
        m = o["me"]
        pos = [m["x"], m["y"], m["z"]]
        if self.path and self.goal == goal:
            points = self.path
        else:
            if self.preaim_goal != goal or not self.preaim_path:
                self.preaim_path = self.route(pos, goal)
                self.preaim_goal = list(goal)
            points = self.preaim_path
        waypoint = next((p for p in points if math.dist(pos[:2], p[:2]) >= 1.0), goal)
        direction = math.atan2(-(waypoint[1]-m["y"]), waypoint[0]-m["x"])
        recent = any(b < a for a, b in zip(self.hp_window, list(self.hp_window)[1:]))
        map_index = PREAIM_MAPS.index(self.map_id)
        x = np.asarray(pos + [math.sin(m["yaw"]), math.cos(m["yaw"]),
                       math.sin(direction), math.cos(direction), float(recent)]
                       + [float(i == map_index) for i in range(5)], dtype=np.float32)
        if self.goal_features_goal != goal:
            self.goal_features = GoalFeatures(self.map_data, goal)
            self.goal_features_goal = list(goal)
        x = np.concatenate((x, np.asarray(self.goal_features(pos,m['yaw']),dtype=np.float32)))
        low = self.preaim["xyz_min"][map_index]
        span = self.preaim["xyz_max"][map_index] - low
        x[:3] = 2 * (x[:3] - low) / np.where(span == 0, 1, span) - 1
        x[np.flatnonzero(span == 0)] = 0
        x = np.maximum(x @ self.preaim["w1"] + self.preaim["b1"], 0)
        x = np.maximum(x @ self.preaim["w2"] + self.preaim["b2"], 0)
        scores = x @ self.preaim["w3"] + self.preaim["b3"]
        self.view_action = float(self.preaim["yaw_rates"][int(np.argmax(scores))])
        self.view_until = tick + 6
        return self.view_action

    def move(self, o, goal, action):
        m = o["me"]
        pos = [m["x"], m["y"], m["z"]]
        tick = o["match_tick"]
        if tick >= self.escape_until and (self.goal != goal or not self.path):
            self.path, self.goal = self.route(pos, goal), list(goal)
        view_yaw = self.preaim_yaw(o, goal)
        if tick < self.escape_until:
            yaw = angle(self.escape_yaw - m["yaw"])
            return dict(action, move_forward=0.9 * math.cos(yaw),
                        move_right=-0.9 * math.sin(yaw),
                        yaw_rate=view_yaw,
                        pitch_rate=clip(-m["pitch"] / 0.1), walk=False,
                        jump=bool(m["grounded"] and tick % 30 == 0))
        # Navmesh samples can be above the actual foot position on a slope.
        while (len(self.path) > 1 and
               math.dist(pos[:2], self.path[0][:2]) < 1.0 and
               abs(pos[2] - self.path[0][2]) < 2.0):
            self.path.pop(0)
        point = self.path[0]
        dx, dy = point[0]-pos[0], point[1]-pos[1]
        move_yaw = angle(math.atan2(-dy, dx) - m["yaw"])
        moved = (self.last_position is None
                 or distance(pos, self.last_position) > 0.01)
        self.stuck = 0 if moved else self.stuck + 1
        self.last_position = pos
        action.update(move_forward=0.75 * math.cos(move_yaw),
                      move_right=-0.75 * math.sin(move_yaw),
                      yaw_rate=view_yaw,
                      pitch_rate=clip(-m["pitch"] / 0.1), walk=False)
        if self.anchor is None or math.dist(pos[:2], self.anchor[:2]) > 0.6:
            self.anchor, self.anchor_tick = pos, tick
        if tick >= self.escape_until and tick - self.anchor_tick > 60:
            # Commit to leaving a blocked corner; small sidesteps must not
            # immediately reset recovery and send us into the same obstacle.
            self.escapes += 1
            turn = (1 if (o["seat"] + self.escapes) % 2 else -1)
            self.escape_yaw = m["yaw"] + turn * (1.2 + 0.4 * (self.escapes % 3))
            self.escape_until = tick + 120
            self.anchor, self.anchor_tick = pos, self.escape_until
            self.path = []
        if tick < self.escape_until:
            yaw = angle(self.escape_yaw - m["yaw"])
            action.update(move_forward=0.9 * math.cos(yaw),
                          move_right=-0.9 * math.sin(yaw),
                          yaw_rate=view_yaw,
                          jump=bool(m["grounded"] and tick % 30 == 0))
        elif point[2] - pos[2] > 0.45 and math.hypot(dx, dy) < 1.8:
            action["jump"] = bool(m["grounded"] and tick % 24 == 0)
        return action

    def act(self, o):
        if "map" in o:
            self.map_data, self.map_id = o["map"], o["map"]["id"]
            self.pending_map = self.map_data
        # The opening observation is large. Build the navigation graph on a
        # later buy callback so JSON decoding and graph work use separate budgets.
        if self.pending_map is not None and ("map" not in o or o["phase"] == "live"):
            self.load_map(self.pending_map)
            self.pending_map = None
        if self.round != o["round_index"]:
            self.round = o["round_index"]
            self.path, self.goal = [], None
            self.last_position, self.stuck = None, 0
            self.anchor, self.anchor_tick = None, 0
            self.escape_until, self.escapes = 0, 0
            self.combat_memory = None
            self.hp_window.clear()
            self.view_until, self.view_action = -1, 0.0
            self.preaim_path, self.preaim_goal = [], None
        m = o["me"]
        self.hp_window.append(float(m["hp"]))
        if not m["alive"] or o["phase"] not in ("buy", "live"):
            self.combat_memory = None
            return {}
        if o["phase"] == "buy":
            self.combat_memory = None
            return self.buy(o)
        slot = 0 if m["weapons"][0] is not None else 1
        gun = m["weapons"][slot]
        action = {"weapon_slot": slot}
        holding_combat = (self.combat_memory is not None
                          and 0 <= o["match_tick"] - self.combat_memory[0]
                          < COMBAT_GRACE_TICKS)
        if (gun and gun["reserve"] > 0 and not gun["reload_until"]
                and (gun["ammo"] == 0
                     or (not o["visible"] and not holding_combat
                         and gun["ammo"] * 3 < MAGAZINE_CAPACITY[gun["id"]]))):
            action["reload"] = True
        pos = [m["x"], m["y"], m["z"]]
        bomb = o["bomb"]
        patrol = 0 if m["carrying_bomb"] else o["round_tick"] // 1800
        index = (o["round_index"] + o["seat"] % 2 + patrol) % len(self.sites)
        site = self.sites[index]
        goal = list(site["center"])
        planted = bomb["state"] == "planted"
        if planted and bomb.get("position"):
            goal = list(bomb["position"])
        if o["side"] == "attack" and bomb["state"] == "world" and bomb.get("position"):
            goal = list(bomb["position"])
            if distance(pos, goal) < 1.2:
                return dict(action, use="pickup", pickup_id=bomb["id"])
        if (o["side"] == "defend" and planted
                and bomb.get("position")
                and distance(pos, goal) < 2.0):
            return dict(action, use="defuse")
        radius = site["radius"] * 0.5
        at_site = distance(pos, site["center"]) < radius
        if m["carrying_bomb"] and at_site:
            return dict(action, use="plant")
        if o["visible"] and not m["blind_ticks"]:
            self.view_until = -1
            return self.combat(o, action, gun)
        if holding_combat:
            self.view_until = -1
            # 短暂丢失目标时不切回导航。
            _, target, forward, right, crouch = self.combat_memory
            dx, dy = target[0] - m["x"], target[1] - m["y"]
            eye = 0.95 if m["crouch"] else 1.62
            dz = target[2] - m["z"] - eye
            punch = gun.get("aim_punch", {}) if gun else {}
            yaw = angle(math.atan2(-dy, dx) - m["yaw"]
                        - 2 * punch.get("yaw", 0.0))
            pitch = math.atan2(dz, max(0.1, math.hypot(dx, dy)))
            pitch -= m["pitch"] + 2 * punch.get("pitch", 0.0)
            return dict(action, move_forward=forward, move_right=right,
                        crouch=crouch, fire=False,
                        yaw_rate=clip(yaw / 0.15),
                        pitch_rate=clip(pitch / 0.1))
        if self.combat_memory is not None:
            # 导航卡住计时从交战结束重新开始。
            self.combat_memory = None
            self.anchor, self.anchor_tick = pos, o["match_tick"]
            self.last_position, self.stuck = None, 0
            self.escape_until, self.escapes = 0, 0
        if (o["side"] == "attack" and planted
                and distance(pos, goal) < 8):
            return dict(action, yaw_rate=self.preaim_yaw(o, goal), walk=True)
        # Give each teammate room to leave its spawn before entering a narrow route.
        if o["round_tick"] < 360 + (o["seat"] % 5) * 90:
            return action
        return self.move(o, goal, action)

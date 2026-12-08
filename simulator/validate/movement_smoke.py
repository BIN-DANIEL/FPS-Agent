"""Analytic sanity checks of the movement model (no recordings needed): python -m validate.movement_smoke <static.json of a whitebox map>"""
import sys, os, json, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fpssim.collision import BoxWorld
from fpssim.movement import Mover, PlayerState
m = json.loads(open(sys.argv[1]).readline())['map']
w = BoxWorld(m); mv = Mover()
res = {}
# 1) accel to steady speed, rifle (ak47 5.461), input 0.75
s = PlayerState(x=60, y=100, z=w.ground_z, yaw=-math.pi / 2)  # yaw -pi/2 -> forward = +y
for t in range(40): mv.step(s, {'move_forward': 0.75}, 5.461, w, [], t)
res['steady_speed_ak_0.75'] = round(s.speed, 4)
# 2) stop distance/time (friction)
for t in range(60): mv.step(s, {}, 5.461, w, [], 40 + t)
res['speed_after_1s_release'] = round(s.speed, 4)
# 3) jump apex
s = PlayerState(x=60, y=100, z=w.ground_z); apex = 0
mv.step(s, {'jump': True}, 5.461, w, [], 0)
for t in range(1, 80):
    mv.step(s, {}, 5.461, w, [], t); apex = max(apex, s.z - w.ground_z)
res['jump_apex_m'] = round(apex, 4); res['landed'] = s.grounded
# 4) wall stop: run into the north shell wall (y<8) from y=20 heading -y
s = PlayerState(x=60, y=20, z=w.ground_z, yaw=math.pi / 2)  # forward=(0,-1)
for t in range(300): mv.step(s, {'move_forward': 1.0}, 5.461, w, [], t)
res['wall_stop_y'] = round(s.y, 4); res['expected_y'] = 8 + 0.3
# 5) stairs: walk up rise_equipment (x=118, y 71..85, z 0->2.4, axis y)
s = PlayerState(x=118, y=66, z=w.ground_z, yaw=-math.pi / 2)
for t in range(600): mv.step(s, {'move_forward': 1.0}, 5.461, w, [], t)
res['stairs_top_z'] = round(s.z, 4); res['stairs_y'] = round(s.y, 2)
print(json.dumps(res, indent=1))

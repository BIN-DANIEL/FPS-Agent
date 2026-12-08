"""Stream a public frames.jsonl.gz into a compact npz (never decompresses to disk).
usage: extract_frames.py <rec_dir> [out.npz]
"""
import gzip, json, sys, numpy as np, os
NUM = ['x','y','z','yaw','pitch','hp','armor','vx','vy','vz','stamina','cash','lean_offset','ads_progress','height',
       'jump_buffer_remaining','step_distance','land_until','jump_ready','speed','switch_until','shot_ready','blind_until',
       'blind_start','pickup_ready_tick','throw_ready','reattach_until','climb_velocity','zoom_fov','ammo','reload','recoil','sprint_last']
BOOL = ['alive','crouch','grounded','sprinting','walk','quiet','duck','last_jump','objective_locked','helmet','stand_blocked']
INT = ['active_slot','zoom_level','team','death_tick']
CAT = ['stance','air_phase','activity','movement_mode','weapon_id','side']
WNUM = ['ammo','reserve','shot_ready','recoil_pitch','recoil_yaw','shots','last_shot','reload_until','inaccuracy',
        'ap_index','ap_pitch','ap_yaw','ap_velPitch','ap_velYaw','ap_viewPitch','ap_viewYaw']
def nz(v, d=-1):
    return d if v is None else v
def main(rec, out):
    vocab = {c: {} for c in CAT}
    rows = []
    glob = []
    vis = []
    f = gzip.open(os.path.join(rec, 'frames.jsonl.gz'))
    for line in f:
        d = json.loads(line)
        P = d['players']
        arr = np.zeros((10, len(NUM)+len(BOOL)+len(INT)+len(CAT)+len(WNUM)+3), np.float32)
        for i, p in enumerate(P):
            r = []
            for k in NUM: r.append(nz(p.get(k), 0.0))
            for k in BOOL: r.append(float(bool(p.get(k))))
            for k in INT:
                v = p.get(k)
                if k == 'death_tick': v = (p.get('death') or {}).get('tick', -1) if isinstance(p.get('death'), dict) else -1
                r.append(nz(v))
            for k in CAT:
                v = p.get(k); r.append(vocab[k].setdefault(str(v), len(vocab[k])))
            w = None
            ws = p.get('weapons') or []
            a = p.get('active_slot', 0)
            if 0 <= a < len(ws): w = ws[a]
            if w:
                ap = w.get('aim_punch') or {}
                wv = [nz(w.get('ammo')), nz(w.get('reserve')), nz(w.get('shot_ready')), nz(w.get('recoil_pitch')), nz(w.get('recoil_yaw')),
                      nz(w.get('shots')), nz(w.get('last_shot')), nz(w.get('reload_until')), nz(w.get('inaccuracy'))] + \
                     [ap.get(k, 0) for k in ('index','pitch','yaw','velPitch','velYaw','viewPitch','viewYaw')]
                tp = float(bool((w.get('trigger_state') or {}).get('pressed')))
            else:
                wv = [-1]*len(WNUM); tp = -1
            r += wv
            r += [tp, float(p['id']), float(len(ws))]
            arr[i] = r
        rows.append(arr)
        b = d.get('bomb') or {}
        glob.append([d['tick'], d['match_tick'], d['round_tick'], d['round_index'], d['phase_end_tick'],
                     nz(d.get('fuse_end_tick')), b.get('plant_progress') or 0, b.get('defuse_progress') or 0,
                     {'ready':0}.get(d['phase'], ['buy','live','post','finished'].index(d['phase']))])
        m = np.zeros(10, np.int32)
        for i, l in enumerate(d.get('visible') or []):
            for s in l: m[i] |= 1 << s
        vis.append(m)
    cols = NUM+BOOL+INT+CAT+WNUM+['trig','id','nweap']
    np.savez_compressed(out, P=np.stack(rows), G=np.array(glob, np.float64), vis=np.stack(vis),
                        cols=np.array(cols), vocab=json.dumps(vocab))
if __name__ == '__main__':
    rec = sys.argv[1]
    main(rec, sys.argv[2] if len(sys.argv) > 2 else os.path.join(rec, 'frames.npz'))

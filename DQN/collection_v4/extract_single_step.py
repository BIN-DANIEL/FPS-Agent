"""Extract one observation transition per preaim action."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
from extract_v4 import reward, GAMMA, MAPS, FEATURES, build_features

ACTIONS = [1, 0, -1]
KEYS = ('s','a','s_next','r','done','discount','n_observations','source_id','episode_seed',
        'start_tick','end_tick','discovery_reward','rear_bonus','damage_loss','heading_reward','truncated')
INTS = {'a','n_observations','source_id','episode_seed','start_tick','end_tick'}

def extract_map(sources, out, map_id):
    columns = {k:[] for k in KEYS}
    audit, stats, identities = [], Counter(), set()
    for source_id, source in enumerate(sources):
        for folder in sorted((source/map_id).glob('seed_*')):
            summary_path = folder/'summary.json'
            if not summary_path.exists():
                audit.append(dict(source_id=source_id, episode=folder.name, excluded='missing completed summary'))
                stats['incomplete_episodes'] += 1
                continue
            summary = json.loads(summary_path.read_text())
            assert not any(summary['faults']), folder
            raw = folder/'transitions.jsonl.gz'
            seed = int(folder.name.split('_')[-1])
            added = 0
            previous = None
            with gzip.open(raw, 'rt') as stream:
                for index, line in enumerate(stream):
                    row = json.loads(line)
                    before, after = row['observation'], row['next_observation']
                    assert after['match_tick']-before['match_tick'] == 3
                    if previous is not None:
                        assert previous['next_state'] == row['state']
                        assert previous['next_observation'] == before
                    if row['controller'] == 'preaim':
                        assert before['me']['alive']
                        assert not before['visible'] or before['me']['blind_ticks']
                        yaw = row['action']['yaw_rate']
                        assert yaw in ACTIONS and yaw == row['macro']['yaw_rate']
                        identity = (seed, before['match_tick'])
                        assert identity not in identities, (map_id, identity)
                        identities.add(identity)
                        parts = reward(row)
                        done = bool(parts['found'] or not after['me']['alive'] or row['terminated'])
                        sample = dict(s=build_features(row['state'], map_id, before['side']),
                            a=ACTIONS.index(yaw), s_next=build_features(row['next_state'],map_id,after['side']),
                            r=parts['discovery_reward']-parts['damage_loss']+parts['heading_reward'],
                            done=done, discount=GAMMA, n_observations=1, source_id=source_id,
                            episode_seed=seed, start_tick=before['match_tick'], end_tick=after['match_tick'],
                            truncated=bool(row['truncated'] and not done),
                            **{k:parts[k] for k in ('discovery_reward','rear_bonus','damage_loss','heading_reward')})
                        for key in KEYS:
                            columns[key].append(sample[key])
                        stats['discovery_samples'] += int(parts['found'])
                        stats['rear_discovery_samples'] += int(parts['rear_bonus'] > 0)
                        added += 1
                    previous = row
                raw_count = index+1
            assert raw_count == summary['transitions']
            assert previous['terminated'] or previous['truncated']
            stats['episodes'] += 1
            stats['raw_rows'] += raw_count
            audit.append(dict(source_id=source_id, episode=folder.name, raw_rows=raw_count, samples=added,
                raw_bytes=raw.stat().st_size, raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest()))
    arrays = {k:np.asarray(v,dtype=np.int64 if k in INTS else np.bool_ if k in ('done','truncated') else np.float32)
              for k,v in columns.items()}
    n = len(arrays['a'])
    assert n and arrays['s'].shape == arrays['s_next'].shape == (n,21)
    assert all(np.isfinite(v).all() for v in arrays.values())
    assert np.all(arrays['end_tick']-arrays['start_tick'] == 3)
    assert np.all(arrays['discount'] == np.float32(GAMMA))
    assert np.all(arrays['n_observations'] == 1)
    assert np.all(arrays['heading_reward'] <= 0)
    assert np.all(arrays['done'][arrays['discovery_reward'] > 0])
    assert not np.any(arrays['truncated'] & arrays['done'])
    np.testing.assert_allclose(arrays['r'],arrays['discovery_reward']-arrays['damage_loss']+arrays['heading_reward'],atol=3e-5)
    expected = 0
    legacy = ['dataset_2230_memory_side_age','dataset_overnight_20261126','dataset_overnight_20261126_shard2']
    for name in legacy:
        old = sources[0].parent/name/(map_id+'.npz')
        if old.exists():
            with np.load(old,allow_pickle=False) as pack:
                expected += int(pack['n_observations'].sum())
    assert n == expected, (map_id,n,expected)
    path = out/(map_id+'.npz')
    tmp = path.with_suffix('.npz.part')
    with tmp.open('wb') as dst:
        np.savez_compressed(dst,**arrays)
    with np.load(tmp,allow_pickle=False) as pack:
        assert set(pack.files) == set(KEYS)
        for k in KEYS:
            assert np.array_equal(pack[k],arrays[k]), k
    tmp.replace(path)
    counts = np.bincount(arrays['a'],minlength=3).tolist()
    result = dict(map_id=map_id,file=path.name,samples=n,action_counts=counts,
        bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        reward_min=float(arrays['r'].min()),reward_max=float(arrays['r'].max()),**stats)
    (out/(map_id+'.audit.json')).write_text(json.dumps(dict(summary=result,episodes=audit),indent=2))
    print(json.dumps(result),flush=True)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sources',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    assert len(a.sources)==3 and all(s.is_dir() for s in a.sources)
    a.out.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(extract_map,a.sources,a.out,m) for m in MAPS]
        results=[f.result() for f in futures]
    metadata=dict(schema='preaim-single-observation.v1',sources=[str(s.resolve()) for s in a.sources],
        maps=results,samples=sum(r['samples'] for r in results),state_features=FEATURES,
        map_id_to_index={m:i for i,m in enumerate(MAPS)},gamma_per_observation=GAMMA,
        actions={str(i):dict(yaw_rate=y,observations=1) for i,y in enumerate(ACTIONS)},
        seconds_per_observation=.05,training_initialization='scratch',
        memory_encoding='distance/160; relative sin/cos; attack=1 defend=0; age ticks/3600; no memory=(-1,0,0,-1); no expiry',
        reward_definition='Unchanged per-ob reward: discovery=100+200*(1-min(abs(enemy yaw error)/55deg,1)), +100 iff discovery facing vs movement >90deg; subtract HP+armor loss; subtract .25*(1-cos(midpoint yaw vs movement)); no reward repetition.',
        heading_penalty=dict(coefficient=.5,rule='.5*(ticks/6)*(cos(relative_midpoint_yaw)-1)'),
        bootstrap='One gamma per 3 ticks; done on discovery/death/arrival/round_end; timeout bootstraps.',
        combat='Exclude combat/memory rows; preaim may resume as a new segment after combat.',
        validation='Every per-map count equals sum of old macro observation counts; finite fields, chronology, reward, deduplication, disk roundtrip verified.')
    (a.out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(dict(status='completed',samples=metadata['samples'],validation='passed')),flush=True)

if __name__=='__main__':
    main()

"""Join preserved observable sounds to single-observation transitions."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'scripts'))
from preaim_sound_features import SoundFeatures, SOUND_FEATURES, BINS, AGE_CAP_TICKS


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def convert(source, out, entry):
    path=source/entry['file']
    assert digest(path)==entry['sha256']
    with np.load(path,allow_pickle=False) as pack:
        arrays={k:pack[k] for k in pack.files}
    n=len(arrays['a'])
    assert arrays['s'].shape==arrays['s_next'].shape==(n,21)
    s, sn = arrays['s'], arrays['s_next']
    arrays['s']=np.zeros((n,21+len(SOUND_FEATURES)),dtype=np.float32)
    arrays['s_next']=np.zeros_like(arrays['s'])
    arrays['s'][:,:21], arrays['s_next'][:,:21] = s,sn
    arrays['s'][:,-1] = arrays['s_next'][:,-1] = 1.
    change=np.flatnonzero((arrays['source_id'][1:]!=arrays['source_id'][:-1]) |
                          (arrays['episode_seed'][1:]!=arrays['episode_seed'][:-1]))+1
    bounds=np.r_[0,change,n]
    ranges={(int(arrays['source_id'][a]),int(arrays['episode_seed'][a])):(int(a),int(b))
            for a,b in zip(bounds[:-1],bounds[1:])}
    assert len(ranges)==len(bounds)-1
    stats=Counter()
    seen=set()
    audio=source/'audio'/(entry['map_id']+'.sounds.jsonl.gz')
    with gzip.open(audio,'rt') as stream:
        rows=(json.loads(line) for line in stream)
        for identity, group in itertools.groupby(rows,key=lambda r:(r['source_id'],r['episode_seed'])):
            assert identity not in seen
            seen.add(identity)
            observations={}
            for row in group:
                assert row['map_id']==entry['map_id']
                assert row['next_tick']-row['tick']==3
                for tick,obs in [(row['tick'],row['observation']),(row['next_tick'],row['next_observation'])]:
                    sounds=obs['sounds']
                    if tick in observations:
                        assert observations[tick]==sounds
                    observations[tick]=sounds
            if identity not in ranges:
                continue
            a,b=ranges[identity]
            requests={}
            for i in range(a,b):
                requests.setdefault(int(arrays['start_tick'][i]),[]).append(('s',i))
                requests.setdefault(int(arrays['end_tick'][i]),[]).append(('s_next',i))
            encoder=SoundFeatures()
            for tick in sorted(observations.keys() | requests.keys()):
                sounds=observations.get(tick,[])
                vector=encoder.update(dict(match_tick=tick,sounds=sounds))
                for key,i in requests.get(tick,[]):
                    arrays[key][i,21:]=vector
                    stats[key+'_with_sound']+=bool(any(vector[:-1]))
                    stats[key+'_with_recent_gunshot']+=vector[-1]<1
            stats['audio_episodes_matched']+=1
    assert np.array_equal(arrays['s'][:,:21],s) and np.array_equal(arrays['s_next'][:,:21],sn)
    for key in ('s','s_next'):
        assert np.isfinite(arrays[key]).all()
        assert np.all((arrays[key][:,21:]>=0)&(arrays[key][:,21:]<=1))
        assert np.all((arrays[key][:,21:-1]==0)|(arrays[key][:,21:-1]==1))
    consecutive=(arrays['source_id'][1:]==arrays['source_id'][:-1]) & (arrays['episode_seed'][1:]==arrays['episode_seed'][:-1]) & (arrays['start_tick'][1:]==arrays['end_tick'][:-1])
    np.testing.assert_array_equal(arrays['s_next'][:-1][consecutive], arrays['s'][1:][consecutive])
    target=out/path.name
    with target.with_suffix('.npz.part').open('wb') as dst:
        np.savez_compressed(dst,**arrays)
    target.with_suffix('.npz.part').replace(target)
    with np.load(target,allow_pickle=False) as check:
        for k in arrays:
            np.testing.assert_array_equal(check[k],arrays[k])
    result=dict(entry,bytes=target.stat().st_size,sha256=digest(target),**stats)
    (out/(entry['map_id']+'.sound_audit.json')).write_text(json.dumps(dict(
        source_samples_sha256=entry['sha256'],source_audio_sha256=digest(audio),
        original_21_features='identical',original_actions_rewards_done='unchanged',
        chronology='passed',reloaded='passed',summary=result),indent=2))
    print(json.dumps(result),flush=True)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    m=json.loads((a.source/'metadata.json').read_text())
    audio=json.loads((a.source/'audio/metadata.json').read_text())
    assert audio['status']=='completed' and audio['validation']=='passed'
    assert m['schema']=='preaim-single-observation.v1'
    for entry in audio['maps']:
        for item in entry['files']:
            assert digest(a.source/'audio'/item['file'])==item['sha256']
    a.out.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(convert,a.source,a.out,entry) for entry in m['maps']]
        results=[f.result() for f in futures]
    meta=dict(m,schema='preaim-single-observation.sound.v1',maps=results,
        source_dataset=str(a.source.resolve()),source_metadata_sha256=digest(a.source/'metadata.json'),
        state_features=m['state_features']+SOUND_FEATURES,
        sound_encoding=dict(types=['gunshot','footstep','jump','land_soft','land_hard','reload','unknown'],
            joint_bins=BINS,rule='Joint multi-hot of type/direction/distance; simultaneous sounds retained; own sounds separate self/self bin.',
            source='ONLY observation.sounds; never simulator audit/source positions/IDs.',
            gunshot_age='min((current_tick-last_nonself_gunshot_tick)/180,1); never heard=1; own shot does not reset; memory persists through combat.',
            age_cap_ticks=AGE_CAP_TICKS,sound_sidecar=str(a.source/'audio/metadata.json')),
        validation='Source hashes and sidecars verified; original 21 inputs/a/r/done unchanged; causal observation join; contiguous states identical; disk roundtrip verified.')
    assert len(meta['state_features'])==141
    (a.out/'metadata.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(dict(status='completed',samples=meta['samples'],input_dim=len(meta['state_features']),validation='passed')),flush=True)

if __name__=='__main__':
    main()

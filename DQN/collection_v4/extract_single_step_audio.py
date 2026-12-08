"""Preserve observable sound and episode provenance before raw-log cleanup."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

MAPS = ['dust2-cs2-v54', 'mirage-cs2-v54', 'borgo-r3-v54', 'molo-r3-v54', 'nevaio-r3-v54']


def write_json(path, value):
    tmp = path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def observable(obs):
    me = obs['me']
    return dict(seat=obs['seat'], side=obs['side'], team=obs['team'],
                me={key:me[key] for key in ('x','y','z','yaw','pitch')},
                sounds=obs['sounds'], heard=obs['heard'])


def event_types(events, key):
    return Counter(str(event.get(key, '__missing_'+key+'__')) for event in events)


def extract_map(sources, out, map_id):
    stats = Counter()
    kinds = {name:Counter() for name in ('observation_sounds','next_observation_sounds','audit_audio_events')}
    audio_path = out/(map_id+'.sounds.jsonl.gz')
    provenance_path = out/(map_id+'.episodes.jsonl.gz')
    assert not audio_path.exists() and not provenance_path.exists()
    omitted = []
    with gzip.open(str(audio_path)+'.part','wt',compresslevel=3) as dst, gzip.open(str(provenance_path)+'.part','wt',compresslevel=3) as provenance:
        for source_id, source in enumerate(sources):
            for folder in sorted((source/map_id).glob('seed_*')):
                summary_path = folder/'summary.json'
                if not summary_path.is_file():
                    omitted.append(dict(source_id=source_id, episode=folder.name,
                                        reason='missing completed summary'))
                    stats['incomplete_episodes'] += 1
                    continue
                summary = json.loads(summary_path.read_text())
                assert not any(summary['faults']), str(folder)
                config = json.loads((folder/'config.json').read_text())
                macros = json.loads((folder/'macros.json').read_text())
                seed = int(folder.name.split('_')[-1])
                assert config['seed']==seed and config['map_id']==map_id
                raw_count = emitted = 0
                with gzip.open(folder/'transitions.jsonl.gz','rt') as stream:
                    for line in stream:
                        row = json.loads(line)
                        before, after = row['observation'], row['next_observation']
                        assert after['match_tick']-before['match_tick']==3
                        assert before['seat']==after['seat']==config['hero_seat']
                        raw_count += 1
                        payload = (before['sounds'] or after['sounds'] or before['heard'] or
                                   after['heard'] or row['audit_audio_events'])
                        if not payload:
                            stats['silent_rows_omitted'] += 1
                            continue
                        value = dict(source_id=source_id,map_id=map_id,episode_seed=seed,
                            tick=before['match_tick'],next_tick=after['match_tick'],controller=row['controller'],
                            observation=observable(before),next_observation=observable(after),
                            audit_audio_events=row['audit_audio_events'])
                        dst.write(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
                        kinds['observation_sounds'].update(event_types(before['sounds'],'type'))
                        kinds['next_observation_sounds'].update(event_types(after['sounds'],'type'))
                        kinds['audit_audio_events'].update(event_types(row['audit_audio_events'],'kind'))
                        stats['rows_with_observable_sound'] += bool(before['sounds'] or after['sounds'] or before['heard'] or after['heard'])
                        emitted += 1
                assert raw_count==summary['transitions'], str(folder)
                provenance.write(json.dumps(dict(source_id=source_id,map_id=map_id,episode_seed=seed,
                    source_episode=str(folder),config=config,summary=summary,macros=macros,
                    raw_rows=raw_count,audio_rows=emitted),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
                stats['episodes'] += 1
                stats['raw_rows'] += raw_count
                stats['audio_rows'] += emitted
                if stats['episodes']%50==0:
                    write_json(out/(map_id+'.progress.json'),dict(status='running',map_id=map_id,**stats))
    for path in (audio_path,provenance_path):
        Path(str(path)+'.part').replace(path)
    audio_rows = provenance_rows = 0
    checked_kinds = {name:Counter() for name in kinds}
    ids = set()
    with gzip.open(audio_path,'rt') as stream:
        for line in stream:
            row = json.loads(line)
            identity = (row['source_id'],row['episode_seed'],row['tick'])
            assert identity not in ids and row['map_id']==map_id
            ids.add(identity)
            assert row['next_tick']-row['tick']==3
            assert row['observation']['seat']==row['next_observation']['seat']
            checked_kinds['observation_sounds'].update(event_types(row['observation']['sounds'],'type'))
            checked_kinds['next_observation_sounds'].update(event_types(row['next_observation']['sounds'],'type'))
            checked_kinds['audit_audio_events'].update(event_types(row['audit_audio_events'],'kind'))
            audio_rows += 1
    provenance_raw = provenance_audio = 0
    with gzip.open(provenance_path,'rt') as stream:
        for line in stream:
            row = json.loads(line)
            assert row['config']['seed']==row['episode_seed'] and row['map_id']==map_id
            assert row['summary']['transitions']==row['raw_rows']
            provenance_rows += 1
            provenance_raw += row['raw_rows']
            provenance_audio += row['audio_rows']
    assert audio_rows==stats['audio_rows']==provenance_audio
    assert provenance_rows==stats['episodes'] and provenance_raw==stats['raw_rows']
    assert stats['audio_rows']+stats['silent_rows_omitted']==stats['raw_rows']
    assert checked_kinds==kinds
    result = dict(status='completed',map_id=map_id,**stats,validation='passed',
        sound_type_counts={key:dict(value) for key,value in kinds.items()},excluded_episodes=omitted,
        files=[dict(file=path.name,bytes=path.stat().st_size,sha256=digest(path))
               for path in (audio_path,provenance_path)])
    write_json(out/(map_id+'.progress.json'),result)
    print(json.dumps({key:result[key] for key in ('map_id','episodes','raw_rows','audio_rows','validation')}),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sources',type=Path,nargs='+',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    assert 1<=args.workers<=2
    sources = [path.resolve() for path in args.sources]
    assert len(set(sources))==len(sources) and all(path.is_dir() for path in sources)
    args.out.mkdir(parents=True,exist_ok=False)
    maps = [name for name in MAPS if any((source/name).is_dir() for source in sources)]
    metadata = dict(schema='preaim-audio-sidecar.v1',status='running',
        started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        sources={str(i):str(source) for i,source in enumerate(sources)},
        scope='all controllers, completed episodes, original per-observation records',
        observable='observation/next_observation sounds and heard copied unchanged; observer pose/seat/side/team retained',
        audit='audit_audio_events are simulator ground-truth audit only; never directly use as observable policy input',
        omissions='Rows with no sounds, no heard and no audit_audio_events omitted; silence implied for absent identity.',
        counts='observation and next-observation counts are separate and overlap; do not sum as unique sound events',
        provenance='Complete episode config, summary and macros retained in compressed per-map sidecars; events.json omitted.',
        state_change='None; 21-dimensional state and training tuples unchanged',
        script_sha256=digest(Path(__file__)))
    write_json(args.out/'metadata.json',metadata)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(extract_map,sources,args.out,map_id) for map_id in maps]
        results=[future.result() for future in futures]
    metadata.update(status='completed',finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        maps=results,episodes=sum(x['episodes'] for x in results),raw_rows=sum(x['raw_rows'] for x in results),
        audio_rows=sum(x['audio_rows'] for x in results),bytes=sum(f['bytes'] for x in results for f in x['files']),
        validation='passed')
    write_json(args.out/'metadata.json',metadata)
    print(json.dumps({key:metadata[key] for key in ('status','episodes','raw_rows','audio_rows','bytes','validation')}),flush=True)


if __name__=='__main__':
    main()

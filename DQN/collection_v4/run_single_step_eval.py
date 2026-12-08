"""Evaluate single-observation preaim on five maps and render replays."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'scripts'))
from preaim_features import FEATURES as BASE_FEATURES
from preaim_sound_features import SOUND_FEATURES, SoundFeatures

ROOT = Path(__file__).resolve().parent
MAPS = ['dust2-cs2-v54','mirage-cs2-v54','borgo-r3-v54','molo-r3-v54','nevaio-r3-v54']
SIDES = ['T','CT','T','CT','T']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seconds', type=int, default=60)
    parser.add_argument('--seed', type=int, default=56000000)
    args = parser.parse_args()
    assert args.seconds > 0
    args.weights = args.weights.resolve()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    config = json.loads(args.weights.with_name('config.json').read_text())
    assert config['architecture'] in ([21,256,512,3],[21+len(SOUND_FEATURES),256,512,3])
    sound_input = config['architecture'][0] == 21+len(SOUND_FEATURES)
    if sound_input:
        assert config['state_features'] == BASE_FEATURES+SOUND_FEATURES
    actions = [config['actions'][str(i)] for i in range(3)]
    assert actions == [dict(yaw_rate=y,observations=1) for y in (1,0,-1)]
    env = dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    (args.out/'model.json').write_text(json.dumps(dict(weights=str(args.weights),sha256=digest,
        architecture=config['architecture'],actions=actions),indent=2))

    def simulate(index):
        map_id, side = MAPS[index], SIDES[index]
        for attempt in range(20):
            seed = args.seed+index*10000+attempt
            folder = args.out/map_id/f'seed_{seed}'
            folder.mkdir(parents=True)
            with (folder/'run.log').open('w') as log:
                result = subprocess.run([sys.executable,'-B',str(ROOT/'scripts/episode.py'),
                    '--map-id',map_id,'--side',side,'--seed',str(seed),'--out',str(folder),
                    '--seconds',str(args.seconds),'--epsilon','0','--single-step',
                    '--weights',str(args.weights)],stdout=log,stderr=subprocess.STDOUT,env=env,timeout=300)
            if result.returncode == 3:
                continue
            if result.returncode:
                raise RuntimeError(str(folder/'run.log'))
            episode_config = json.loads((folder/'config.json').read_text())
            assert episode_config['model_sha256'] == digest
            assert episode_config['single_step'] and episode_config['epsilon'] == 0
            summary = json.loads((folder/'summary.json').read_text())
            assert not any(summary['faults'])
            macros = json.loads((folder/'macros.json').read_text())
            for macro in macros:
                assert macro['planned_observations'] == macro['actual_observations'] == 1
                assert macro['actual_ticks'] == 3 and not macro['exploration']
                assert macro['action_index'] == max(range(3),key=lambda i:macro['model_q'][i])
            action_counts = [0,0,0]
            sound_features, sound_round = SoundFeatures(), None
            sound_rows_checked = 0
            with gzip.open(folder/'transitions.jsonl.gz','rt') as stream:
                for line in stream:
                    row = json.loads(line)
                    if sound_input:
                        observation = row['observation']
                        if sound_round != observation['round_index']:
                            sound_features, sound_round = SoundFeatures(), observation['round_index']
                        sound_vector = sound_features.update(observation)
                    if row['controller'] != 'preaim':
                        continue
                    macro = row['macro']
                    if sound_input:
                        assert macro['sound_features'] == sound_vector
                        sound_rows_checked += 1
                    assert row['observation']['match_tick'] == macro['start_tick']
                    assert row['next_observation']['match_tick']-macro['start_tick'] == 3
                    assert row['action']['yaw_rate'] == (1,0,-1)[macro['action_index']]
                    action_counts[macro['action_index']] += 1
            assert sum(action_counts) == len(macros)
            summary.update(folder=str(folder),side=side,preaim_action_counts=action_counts,
                           single_observation_decision_validation='passed',
                           sound_input_validation='passed' if sound_input else 'not_applicable',
                           sound_rows_checked=sound_rows_checked)
            print(json.dumps(summary),flush=True)
            return summary
        raise RuntimeError(f'No valid layout: {map_id} {side}')

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(simulate,range(5)))
    (args.out/'simulation_results.json').write_text(json.dumps(results,indent=2))

    def render(result):
        folder = Path(result['folder'])
        with (folder/'render.log').open('w') as log:
            subprocess.run([sys.executable,'-B',str(ROOT/'render_video.py'),str(folder)],
                stdout=log,stderr=subprocess.STDOUT,env=env,timeout=600,check=True)
        report = json.loads((folder/'video_validation.json').read_text())
        assert report['decoded_without_errors'] and report['frames'] == result['transitions']
        result['video'] = str(folder/'episode.mp4')
        result['video_validation'] = report
        print(json.dumps(dict(map_id=result['map_id'],video=result['video'])),flush=True)
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(render,results))
    assert hashlib.sha256(args.weights.read_bytes()).hexdigest() == digest
    (args.out/'results.json').write_text(json.dumps(results,indent=2))
    print(args.out,flush=True)


if __name__ == '__main__':
    main()

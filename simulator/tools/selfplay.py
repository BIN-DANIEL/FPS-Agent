"""Run one full match in the local Arena with 10 copies of a policy module (default: official kit baseline).
usage: python3 tools/selfplay.py [--map MAP] [--seed N] [--agent PATH] [--max-steps N] [--out events.jsonl]"""
import argparse, importlib.util, json, os, sys, time, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fpssim.arena import Arena


def load_agent(path, k):
    spec = importlib.util.spec_from_file_location(f'agent_{k}', path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default=None); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--agent', default='./fps_data/fps_platform/kit/agent/agent.py')
    ap.add_argument('--max-steps', type=int, default=10 ** 9); ap.add_argument('--out', default='')
    a = ap.parse_args()
    ar = Arena()
    t0 = time.time()
    obs = ar.reset(map_id=a.map, seed=a.seed)
    agent_dir = os.path.dirname(os.path.abspath(a.agent))
    sys.path.insert(0, agent_dir)
    agents = [load_agent(a.agent, k) for k in range(10)]
    for k, m in enumerate(agents):
        if hasattr(m, 'init'): m.init(dict(seat=k, seed=a.seed * 10 + k, weights_dir=agent_dir))
    print('map', ar.map_id, 'reset', round(time.time() - t0, 2), 's', flush=True)
    step = 0; done = False; errs = collections.Counter(); tact = 0.0
    while not done and step < a.max_steps:
        acts = []
        for k, m in enumerate(agents):
            t1 = time.time()
            try:
                acts.append(m.act(obs[k]) or {})
            except Exception as ex:
                errs[type(ex).__name__ + ':' + str(ex)[:80]] += 1; acts.append({})
            tact += time.time() - t1
        obs, ev, done, info = ar.step(acts)
        step += 1
        if step % 2000 == 0:
            print('step', step, 'tick', info['tick'], 'round', ar.round_index, 'wins', info['round_wins'],
                  'sim %.1fs agents %.1fs' % (time.time() - t0 - tact, tact), flush=True)
    c = collections.Counter(e['type'] for e in ar.events)
    print('done', done, 'steps', step, 'wins', ar.round_wins, 'winner', ar.winner, 'faults', ar.faults)
    print('events', dict(c.most_common(25)))
    print('agent errors', dict(errs.most_common(5)))
    print('wall %.1fs (agents %.1fs)' % (time.time() - t0, tact))
    if a.out:
        with open(a.out, 'w') as f:
            for e in ar.events: f.write(json.dumps(e) + '\n')


if __name__ == '__main__':
    main()

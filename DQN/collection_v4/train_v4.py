import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn


def make_model(input_dim=21, output_dim=13):
    return nn.Sequential(
        nn.Linear(input_dim, 256), nn.ReLU(),
        nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, output_dim),
    )


def normalize_positions(states, bounds):
    result = states.copy()
    low = np.asarray(bounds['min'], dtype=np.float32)
    span = np.asarray(bounds['max'], dtype=np.float32) - low
    result[:, :3] = 2 * (result[:, :3] - low) / np.where(span == 0, 1, span) - 1
    result[:, np.flatnonzero(span == 0)] = 0
    return result


def td_target(target, next_states, rewards, dones, discounts):
    with torch.no_grad():
        future = target(next_states).max(dim=1).values
        return rewards + discounts * (~dones).float() * future


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--static', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--sync-steps', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=20261125)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError('Metal GPU is unavailable; run with GPU access enabled')
    if args.epochs < 1 or args.batch_size < 1 or args.sync_steps < 1:
        raise ValueError('Epochs, batch size and sync interval must be positive')
    device = torch.device('mps')
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    merged = None
    if args.data.is_file():
        with np.load(args.data, allow_pickle=False) as pack:
            metadata = json.loads(str(pack['metadata_json']))
            merged = {k:pack[k] for k in ('s','a','s_next','r','done','discount','map_id')}
    else:
        metadata = json.loads((args.data / 'metadata.json').read_text())
    input_dim = len(metadata['state_features'])
    output_dim = len(metadata['actions'])
    assert set(metadata['actions']) == {str(i) for i in range(output_dim)}
    columns = {k: [] for k in ('s', 'a', 's_next', 'r', 'done', 'discount')}
    bounds_by_map = {}
    source_hashes = {}
    if merged is not None:
        source_hashes[args.data.name] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    map_counts = []
    for entry in metadata['maps']:
        name = entry['map_id']
        map_counts.append(entry['samples'])
        static = json.loads((args.static / f'static_{name}.json').read_text())['map']
        assert static['id'] == name
        bounds = static['bounds']
        bounds_by_map[name] = bounds
        if merged is not None:
            mask = merged['map_id'] == name
            data = {k:merged[k][mask] for k in columns}
        else:
            path = args.data / entry['file']
            source_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as pack:
                data = {k:pack[k] for k in columns}
        assert len(data['a']) == entry['samples']
        for key in columns:
            value = data[key]
            if key in ('s', 's_next'):
                assert value.shape == (entry['samples'], input_dim)
                value = normalize_positions(value, bounds)
            assert np.all(np.isfinite(value))
            columns[key].append(value)
    for name in metadata['map_id_to_index']:
        if name not in bounds_by_map:
            static = json.loads((args.static / f'static_{name}.json').read_text())['map']
            assert static['id'] == name
            bounds_by_map[name] = static['bounds']
    dataset = {k: torch.from_numpy(np.concatenate(v)).to(device) for k, v in columns.items()}
    del columns
    n = len(dataset['a'])
    assert n == metadata['samples']
    assert dataset['a'].dtype == torch.int64 and dataset['done'].dtype == torch.bool
    assert torch.all((dataset['a'] >= 0) & (dataset['a'] < output_dim)).item()
    steps_per_epoch = math.ceil(n / args.batch_size)
    model = make_model(input_dim, output_dim).to(device)
    target = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    config = dict(
        architecture=[input_dim, 256, 512, output_dim], activation='ReLU', output_activation=None,
        optimizer='Adam', lr=args.lr, gamma_per_observation=metadata['gamma_per_observation'], loss='mean_squared_error',
        batch_size=args.batch_size, epochs=args.epochs, sync_steps=args.sync_steps,
        seed=args.seed, device=str(device), torch_version=str(torch.__version__),
        samples=n, steps_per_epoch=steps_per_epoch,
        parameter_count=sum(p.numel() for p in model.parameters()),
        data_dir=str(args.data.resolve()), source_sha256=source_hashes,
        state_features=metadata['state_features'], actions=metadata['actions'],
        memory_encoding=metadata.get('memory_encoding'),
        sound_encoding=metadata.get('sound_encoding'),
        map_id_to_index=metadata['map_id_to_index'], normalization=bounds_by_map,
        normalization_rule='xyz: 2*(value-min)/(max-min)-1; zero span gives 0; goal distance divided by 160; no clipping; sound joint indicators 0/1 and nonself-gunshot age min(ticks/180,1), never=1 when present',
        reward_scale=1, timeout='done=false; retain bootstrap',
        sampling='equal probability per map; uniform within map; replacement',
        initialized_from=None,
        initialization='PyTorch default random initialization for all layers; no checkpoint loaded',
        reward_definition=metadata['reward_definition'],
        optimizer_initialization='fresh Adam; target copied from random online model',
        heading_penalty=metadata.get('heading_penalty'),
        goal_distance_scale=160.0,
        validation_split=None,
    )
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'config.json').write_text(json.dumps(config, indent=2))
    print(json.dumps(dict(event='start', **{k: config[k] for k in
                     ('device', 'samples', 'steps_per_epoch', 'parameter_count', 'epochs')})), flush=True)
    global_step = 0
    sync_count = 0
    history = []
    torch.mps.synchronize()
    started = time.perf_counter()
    with (args.out / 'training.jsonl').open('w') as log:
        for epoch in range(1, args.epochs + 1):
            epoch_start = time.perf_counter()
            maps = torch.randint(len(map_counts),(n,))
            counts = torch.tensor(map_counts)
            starts = torch.cat((torch.zeros(1,dtype=torch.int64),counts.cumsum(0)[:-1]))
            order = (starts[maps]+(torch.rand(n)*counts[maps]).long()).to(device)
            totals = torch.zeros(4, device=device)
            for offset in range(0, n, args.batch_size):
                idx = order[offset:offset + args.batch_size]
                s, a, s_next, r, done, discount = [dataset[k][idx] for k in ('s', 'a', 's_next', 'r', 'done', 'discount')]
                y = td_target(target, s_next, r, done, discount)
                q = model(s).gather(1, a[:, None]).squeeze(1)
                error = q - y
                loss = error.square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                global_step += 1
                with torch.no_grad():
                    totals += torch.stack((loss.detach() * len(idx), error.detach().abs().sum(),
                                           q.detach().sum(), y.sum()))
                if global_step % args.sync_steps == 0:
                    target.load_state_dict(model.state_dict())
                    sync_count += 1
                if global_step == 100 or global_step % 1000 == 0:
                    torch.mps.synchronize()
                    elapsed = time.perf_counter() - started
                    progress = dict(event='progress', epoch=epoch, step=global_step,
                                    elapsed_seconds=elapsed,
                                    estimated_total_seconds=elapsed / global_step * steps_per_epoch * args.epochs)
                    print(json.dumps(progress), flush=True)
                    log.write(json.dumps(progress) + '\n')
                    log.flush()
            torch.mps.synchronize()
            values = (totals / n).cpu().tolist()
            if not all(math.isfinite(x) for x in values):
                raise FloatingPointError('Training produced non-finite metrics')
            if not all(torch.isfinite(p).all().item() for p in model.parameters()):
                raise FloatingPointError('Training produced non-finite weights')
            metrics = dict(event='epoch', epoch=epoch, step=global_step,
                           loss=values[0], mean_abs_td=values[1], mean_q=values[2],
                           mean_target=values[3], seconds=time.perf_counter() - epoch_start,
                           target_syncs=sync_count)
            history.append(metrics)
            checkpoint = dict(config=config, epoch=epoch, global_step=global_step,
                              model_state_dict=model.state_dict(),
                              target_state_dict=target.state_dict(),
                              optimizer_state_dict=optimizer.state_dict(),
                              rng_state=torch.get_rng_state(), metrics=metrics)
            torch.save(checkpoint, args.out / f'epoch_{epoch:02d}.pt')
            print(json.dumps(metrics), flush=True)
            log.write(json.dumps(metrics) + '\n')
            log.flush()
    final_path = args.out / f'epoch_{args.epochs:02d}.pt'
    restored = make_model(input_dim, output_dim).to(device)
    restored.load_state_dict(torch.load(final_path, map_location='cpu', weights_only=True)['model_state_dict'])
    with torch.no_grad():
        probe = dataset['s'][:256]
        assert torch.equal(model(probe), restored(probe))
    summary = dict(status='completed', device=str(device), samples=n, epochs=args.epochs,
                   steps=global_step, target_syncs=sync_count,
                   seconds=time.perf_counter() - started, history=history,
                   final_checkpoint=final_path.name, checkpoint_reload='passed',
                   gameplay_evaluation='not_run')
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'history'}), flush=True)


if __name__ == '__main__':
    main()

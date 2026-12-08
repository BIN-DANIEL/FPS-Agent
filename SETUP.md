# Local simulation

Install NumPy and run a smoke match with the contest agent:

```sh
python3 -m pip install numpy
cd simulator
python3 tools/selfplay.py --map nevaio-r3-v54 --seed 1 --agent ../agent.py --max-steps 600
```

Remove `--max-steps 600` for a full match. See [simulator/README.md](simulator/README.md) for the simulator and external map assets. Static map descriptions are bundled. Dust II and Mirage collision meshes are obtained separately using the simulator's documented data setup. The packaged agent reads its Q-table and pre-aim model from `weights/`.

`Q_Learning/` and `DQN/collection_v4/` retain training and extraction code. The DQN trainer uses PyTorch and training datasets supplied separately. The four alternative combat checkpoints are archived under `experiments/combat/`.

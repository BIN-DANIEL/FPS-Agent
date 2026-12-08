#!/usr/bin/env python3
"""Step 1 of the tabular Q-Learning pipeline: build the Q table and its index.

Reads `q_learning_training.jsonl` (one `(s, a, s2, r, done)` per line) and keeps
three things in memory:

    Q[s][a]        value of every (state, action) pair, initialised to 0.0
    N[s][a]        how many times that pair was visited
    actions_of[s]  which actions were ever taken in s
    next_actions[s] the (s2, a2) pairs that can follow s

`next_actions` is what makes a bootstrapped update possible: a transition gives
us `(s, a, s2)`, and `next_actions[s2]` then lists every `(s2, a2)` to look up.

This file stops at that data structure - no update rule is applied yet.

Usage:
  python3 Q_Learning/train_q_learning.py
  python3 Q_Learning/train_q_learning.py --data Q_Learning/q_learning_training.jsonl --demo
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "Q_Learning" / "q_learning_training.jsonl"

N_STATES = 648
N_ACTIONS = 20
TERMINAL = -1


class QTable:
    def __init__(self, n_states: int = N_STATES, n_actions: int = N_ACTIONS):
        self.n_states = n_states
        self.n_actions = n_actions
        self.Q = [[0.0] * n_actions for _ in range(n_states)]
        self.N = [[0] * n_actions for _ in range(n_states)]
        self.R = [[0.0] * n_actions for _ in range(n_states)]  # raw reward sums
        # s -> sorted list of action ids seen in s
        self.actions_of: dict[int, list[int]] = {}
        self.terminal_reward_sum = 0.0

    # ---------------------------------------------------------------- build
    def add(self, s: int, a: int, s2: int | None, r: float, done: bool) -> None:
        self.N[s][a] += 1
        self.R[s][a] += r
        if done:
            self.terminal_reward_sum += r

    # ---------------------------------------------------------------- query
    def actions_in(self, s: int) -> list[int]:
        """Every action ever taken in state s."""
        return self.actions_of.get(s, [])

    def successors_of(self, s2: int) -> list[tuple[int, int]]:
        """Given a successor state s2, every (s2, a2) pair worth looking up.

        This is the bootstrap set for a transition (s, a, s2): we need
        max_a2 Q[s2][a2] over the actions that were actually collected in s2.
        """
        return [(s2, a2) for a2 in self.actions_of.get(s2, [])]

    def best_action(self, s: int) -> tuple[int, float]:
        row = self.Q[s]
        a = max(range(self.n_actions), key=lambda i: row[i])
        return a, row[a]

    # ---------------------------------------------------------------- finalise
    def finalise(self) -> None:
        self.actions_of = {
            s: [a for a in range(self.n_actions) if self.N[s][a]]
            for s in range(self.n_states)
        }
        self.actions_of = {s: v for s, v in self.actions_of.items() if v}


def load(path: Path):
    table = QTable()
    transitions = 0
    terminals = 0
    broken = 0
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            t = json.loads(line)
            s, a, r = t["s"], t["a"], t["r"]
            if not (0 <= s < N_STATES and 0 <= a < N_ACTIONS):
                broken += 1
                continue
            transitions += 1
            if t["done"]:
                terminals += 1
            table.add(s, a, t.get("s2"), r, bool(t["done"]))
    table.finalise()
    return table, transitions, terminals, broken


def read_rows(path: Path):
    """Load the transition file into a compact list of tuples."""
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            t = json.loads(line)
            rows.append((t["s"], t["a"], t.get("s2"), t["r"], bool(t["done"])))
    return rows


def train(table: "QTable", rows, gamma: float = 0.95,
          epochs: int = 10, shuffle: bool = False,
          seed: int = 0) -> dict:
    """Tabular Q-Learning skeleton.

    One update per transition:

        target = r                                   if done / no successor
               = r + gamma * max_a2 Q[s2][a2]        otherwise
        Q[s][a] += alpha_eff * (target - Q[s][a])

    The bootstrap max is taken over ``table.actions_of[s2]`` - the actions that
    were actually collected in s2. A successor with no collected action is
    treated as terminal instead of bootstrapping off an empty (all-zero) row.

    ``alpha_eff = 1/j``; j counts updates per cell across all epochs.

    gamma=0.95 at 20 Hz gives an effective horizon of ~20 decisions.
    """
    import random

    rng = random.Random(seed)
    order = list(range(len(rows)))
    updates = 0
    update_counts = [[0] * table.n_actions for _ in range(table.n_states)]
    bootstrapped = 0
    treated_terminal = 0
    epoch_err = []
    epoch_maxdq = []
    epoch_policy = []
    prev_policy = {}

    def policy_snapshot():
        snap = {}
        for s, acts in table.actions_of.items():
            row = table.Q[s]
            snap[s] = max(acts, key=lambda i: row[i])
        return snap

    prev_policy = policy_snapshot()

    for _ in range(epochs):
        td_abs = 0.0
        max_dq = 0.0
        if shuffle:
            rng.shuffle(order)
        for idx in order:
            s, a, s2, r, done = rows[idx]
            if s2 is None or done:
                target = r
                treated_terminal += 1
            else:
                acts = table.actions_of.get(s2)
                if not acts:
                    target = r
                    treated_terminal += 1
                else:
                    row = table.Q[s2]
                    best = max(row[a2] for a2 in acts)
                    target = r + gamma * best
                    bootstrapped += 1
            update_counts[s][a] += 1
            step = 1.0 / update_counts[s][a]
            delta = target - table.Q[s][a]
            table.Q[s][a] += step * delta
            td_abs += abs(delta)
            max_dq = max(max_dq, abs(delta))
            updates += 1
        epoch_err.append(round(td_abs / max(len(rows), 1), 6))
        epoch_maxdq.append(round(max_dq, 6))
        snap = policy_snapshot()
        changed = sum(1 for k, v in snap.items() if prev_policy.get(k) != v)
        epoch_policy.append(changed)
        prev_policy = snap

    return {
        "updates": updates,
        "mean |TD error| per epoch": epoch_err,
        "max |delta Q| per epoch": epoch_maxdq,
        "argmax changed (states) per epoch": epoch_policy,
        "bootstrapped": bootstrapped,
        "no-bootstrap (terminal or empty s2)": treated_terminal,
        "gamma": gamma,
        "learning rate": "1/j (per-cell cumulative updates)",
        "epochs": epochs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--demo", action="store_true", help="show one s -> (s2, a2) expansion")
    ap.add_argument("--train", action="store_true", help="run Q-Learning updates")
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--shuffle", action="store_true", help="shuffle each epoch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default="", help="write the learned table to this JSON")
    args = ap.parse_args()

    table, transitions, terminals, broken = load(Path(args.data))

    seen_states = len(table.actions_of)
    seen_pairs = sum(len(v) for v in table.actions_of.values())
    print(f"transitions {transitions}   terminal {terminals}   bad rows {broken}")
    print(f"Q table {N_STATES} x {N_ACTIONS} = {N_STATES * N_ACTIONS}")
    print(f"states seen {seen_states}/{N_STATES}   (s,a) seen {seen_pairs}/{N_STATES * N_ACTIONS}")
    print(f"avg visits per seen (s,a) {transitions / max(seen_pairs, 1):.1f}")
    print(f"suspect states (fewer than 20 actions) "
          f"{sum(1 for v in table.actions_of.values() if len(v) < N_ACTIONS)}")

    acts = Counter()
    for v in table.actions_of.values():
        acts.update(v)
    print("action coverage:", " ".join(f"{a}={acts.get(a, 0)}" for a in range(N_ACTIONS)))

    if args.train:
        rows = read_rows(Path(args.data))
        stats = train(table, rows, gamma=args.gamma, epochs=args.epochs,
                      shuffle=args.shuffle, seed=args.seed)
        print("\n--- train ---")
        for k, v in stats.items():
            print(f"  {k}: {v}")
        if args.save:
            Path(args.save).write_text(json.dumps(table.Q))
            print(f"  saved -> {args.save}")

    if args.demo:
        demo = max(table.actions_of, key=lambda s: len(table.successors_of(s)))
        print(f"\nstate {demo}: actions {table.actions_in(demo)}")
        print(f"  successors {len(table.successors_of(demo))} (s2, a2) pairs")
        for s2, a2 in table.successors_of(demo)[:8]:
            print(f"    s2={s2} a2={a2}  Q[s2][a2]={table.Q[s2][a2]:+.4f} N={table.N[s2][a2]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

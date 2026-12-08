#!/usr/bin/env python3
"""Turn the raw collection logs into (s, a, s', r, done) records.

Input : logs/duel_*.jsonl (one line per decision tick, see agent/train_agent.py)
Output: Q_Learning/q_learning_training.jsonl, one transition per line:

    {"s": 228, "a": 12, "s2": 216, "r": -0.0167, "done": false}
    {"s": 240, "a": 3,  "s2": null, "r": 1.1333, "done": true}

`s`/`s2` are the 0..647 state index, `a` is 0..19
(``fire * 10 + crouch * 5 + move``). `s2` is null on a terminal step: the
successor observation of the last step of a chain is not written to the log
(it is only used to settle the reward), so those steps are terminal by contract.

Pairing is strict: two records join only if the previous one is not `done`, the
tick gap is exactly 3 (1 decision tick = 3 engine ticks) and the seat matches.
That stops a broken chain or the next match's first record from being glued on.

Usage:
  python3 Q_Learning/export_transitions.py                  # logs/duel_*.jsonl
  python3 Q_Learning/export_transitions.py logs/*.jsonl --out Q_Learning/q_learning_training.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "Q_Learning" / "q_learning_training.jsonl"


def action_index(a):
    """[fire, crouch, move] -> 0..19."""
    fire, crouch, move = a
    return fire * 10 + crouch * 5 + move


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="*")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    paths = args.logs or sorted(glob.glob(str(ROOT / "logs" / "duel_[0-9]*.jsonl")))
    if not paths:
        print("no input logs", file=sys.stderr)
        return 1

    n_total = n_pair = n_term = 0
    skipped = 0
    states = set()
    pairs = set()
    acts = Counter()
    pending = None

    def flush(rec, nxt=None):
        nonlocal n_pair, n_term
        if rec is None or rec.get("k") is None:
            return
        a = action_index(rec["a"])
        if nxt is not None:
            row = {"s": rec["k"], "a": a, "s2": nxt["k"],
                   "r": rec["r"]["total"], "done": False}
            n_pair += 1
        else:
            row = {"s": rec["k"], "a": a, "s2": None,
                   "r": rec["r"]["total"], "done": True}
            n_term += 1
        states.add(rec["k"])
        pairs.add((rec["k"], a))
        acts[a] += 1
        out.write(json.dumps(row, separators=(",", ":")) + "\n")

    with open(args.out, "w") as out:
        for path in paths:
            with open(path) as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        skipped += 1
                        continue
                    n_total += 1
                    if pending is not None:
                        joins = (
                            not pending["done"]
                            and pending.get("k") is not None
                            and rec.get("k") is not None
                            and rec["seat"] == pending["seat"]
                            and rec["tick"] - pending["tick"] == 3
                        )
                        flush(pending, rec if joins else None)
                    pending = rec
        flush(pending, None)

    print(f"read {n_total} records from {len(paths)} files (bad {skipped})")
    print(f"wrote {n_pair + n_term} transitions -> {args.out}")
    print(f"  non-terminal {n_pair}   terminal {n_term}")
    print(f"  distinct states {len(states)}   distinct (s,a) {len(pairs)}   "
          f"actions used {len(acts)}/20")
    return 0


if __name__ == "__main__":
    sys.exit(main())

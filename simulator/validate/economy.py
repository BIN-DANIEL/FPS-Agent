"""Replay the economy ledger of recorded games from their public events and check every cash transaction.

usage: python3 validate/economy.py <rec_dir>...
Independent re-implementation of the platform rules (fpssim.economy) driven only by non-cash events
(round_end, kill, kill_reward, buy, plant/defuse, side_swap); every recorded `cash` event must match our expected
reason/requested amount, and our running balance must match its `before`/`after`.
"""
import sys, os, json, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fpssim import economy as E


def check(rec):
    evs = [json.loads(l) for l in open(os.path.join(rec, 'events.jsonl'))]
    led = E.Ledger()
    bad = collections.Counter(); ok = collections.Counter(); ex = []
    item_kind = {}
    attack_team = None
    outcome = {e['round_index']: (e['winner'], e['reason'], e) for e in evs if e['type'] == 'round_economy'}
    settled = set()
    for e in evs:
        if e['type'] == 'cash' and e['reason'] in ('round_win', 'round_loss', 'planted_loss') and e['round_index'] not in settled:
            settled.add(e['round_index'])
            w, why, re_ = outcome[e['round_index']]
            led.expect_round_end(w, why, attack_team)
            if list(led.level_before) != list(re_['level_before']) or list(led.level) != list(re_['level_after']):
                bad['loss_level'] += 1; ex.append(('loss_level', re_['round_index'], led.level_before, re_['level_before'], led.level, re_['level_after']))
            else:
                ok['loss_level'] += 1
        t = e['type']
        if t == 'item_create':
            item_kind[e['item_id']] = e['kind']
        elif t == 'round_start':
            attack_team = e['attack_team']
            led.round_start(attack_team)
        elif t == 'cash':
            seat, reason, req = e['seat'], e['reason'], e['requested']
            exp = led.expected(seat, reason, e, item_kind)
            if exp is not None and exp != req:
                bad[reason] += 1
                if len(ex) < 30: ex.append((reason, e['round_index'], seat, 'exp', exp, 'got', req))
            else:
                ok[reason] += 1
            if led.cash[seat] != e['before']:
                bad['balance'] += 1
                if len(ex) < 30: ex.append(('balance', e['round_index'], seat, led.cash[seat], e['before'], reason))
                led.cash[seat] = e['before']
            else:
                ok['balance'] += 1
            after = led.apply(seat, req)
            if after != e['after']:
                bad['clip'] += 1
                led.cash[seat] = e['after']
            else:
                ok['clip'] += 1
    return ok, bad, ex


if __name__ == '__main__':
    OK, BAD = collections.Counter(), collections.Counter()
    exs = []
    for r in sys.argv[1:]:
        ok, bad, ex = check(r)
        OK.update(ok); BAD.update(bad); exs += ex[:5]
    keys = sorted(set(OK) | set(BAD))
    for k in keys:
        n = OK[k] + BAD[k]
        print('%-14s %6d/%6d exact (%.4f)' % (k, OK[k], n, OK[k] / n))
    for x in exs[:25]:
        print('  MISMATCH', x)

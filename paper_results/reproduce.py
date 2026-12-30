#!/usr/bin/env python3
"""Recompute ManyWorlds paper estimates offline, using only Python's standard library."""
import argparse
import csv
import hashlib
import io
import json
from fractions import Fraction
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUTS = {
    'robotwin.csv': 'a68016548c2c3ee76c25acfa53dbf24d65dc489f1b704fb3a0e08d2a35889bfd',
    'audit.csv': '30f2df5f9dddd9f610ef3d5e4a469c4bd82a8dcb0060a9f9e7cafbc3eef18b51',
}
TASKS = ('Hammer', 'Bell', 'Pot', 'Bottles')
SETTINGS = ('Clean', 'Lighting', 'Strong light', 'New background', 'New robot look', 'Mixed')
SEEDS = (0, 1, 2)
ARMS = ('Source', '2D Aug', '2D Aug+', 'Unverified', 'Verified', 'Verified + 2D Aug')
N = 50


def read_rows(name):
    text = (HERE / name).read_text(encoding='ascii')
    if hashlib.sha256(text.encode('ascii')).hexdigest() != INPUTS[name]:
        raise ValueError(f'{name} differs from the paper inputs')
    return csv.DictReader(io.StringIO(text))


def grid():
    table = {}
    for row in read_rows('robotwin.csv'):
        key = row['task'], row['setting'], int(row['training_seed'])
        scores = {arm: int(row[arm]) for arm in ARMS}
        if (key in table or int(row['episodes_per_arm']) != N
                or any(count < 0 or count > N for count in scores.values())):
            raise ValueError(f'Invalid trial counts for {key}')
        table[key] = scores
    if set(table) != set(product(TASKS, SETTINGS, SEEDS)):
        raise ValueError('Incomplete task, setting or training seed grid')
    return table


def rates(table, tasks=TASKS, settings=SETTINGS, seeds=SEEDS):
    """Each cell contains equal numbers of trials, so pooled and macro rates agree."""
    rows = [table[key] for key in product(tasks, settings, seeds)]
    n = N * len(rows)
    counts = {arm: sum(r[arm] for r in rows) for arm in ARMS}
    return {
        'trials_per_arm': n,
        'successes': counts,
        'success_pct': {arm: 100 * c / n for arm, c in counts.items()},
        'gain_pp': {arm: 100 * (counts['Verified'] - c) / n
                    for arm, c in counts.items() if arm != 'Verified'},
    }


def human_audit():
    rows = {r['stratum']: r for r in read_rows('audit.csv')}
    size = {s: int(r['reviewed']) for s, r in rows.items()}
    if size != {'kept': 60, 'start_only': 25, 'other_rejections': 15}:
        raise ValueError('Unexpected audit strata')
    kept = rows['kept']
    total = sum(float(r['total_weight']) for r in rows.values())
    joint = sum(float(r['qualified_weight']) for r in rows.values())
    incompatible = sum(float(r['incompatible_weight']) for r in rows.values())
    selected = float(kept['total_weight'])
    tp = float(kept['qualified_weight'])
    return {
        'raw_reviewed': sum(size.values()),
        'raw_qualified': sum(int(r['qualified']) for r in rows.values()),
        'raw_kept': size['kept'],
        'raw_kept_qualified': int(kept['qualified']),
        'joint_before_pct': 100 * joint / total,
        'joint_precision_pct': 100 * tp / selected,
        'joint_change_pp': 100 * (tp / selected - joint / total),
        'joint_recall_pct': 100 * tp / joint,
        'incompatible_before_pct': 100 * incompatible / total,
        'incompatible_after_pct': 100 * float(kept['incompatible_weight']) / selected,
    }


def sensitivity_line(groups):
    """Interpolate the two equal-weighted setting groups using exact counts."""
    def difference(group):
        counts = groups[group]['successes']
        return Fraction(counts['Verified'] - counts['2D Aug+'], groups[group]['trials_per_arm'])

    a, b = difference('Other four'), difference('Both')
    zero = -a / (b - a) if b != a else None
    return {
        'gain_pp_q0': float(100 * a),
        'gain_pp_q1': float(100 * b),
        'zero_q': float(zero) if zero is not None and 0 <= zero <= 1 else None,
    }


def report():
    table = grid()
    cells = {t: {s: rates(table, (t,), (s,)) for s in SETTINGS} for t in TASKS}
    comparisons = {}
    for arm in ('Unverified', '2D Aug', '2D Aug+'):
        deltas = [cells[t][s]['gain_pp'][arm] for t, s in product(TASKS, SETTINGS)]
        comparisons[arm] = {
            'positive': sum(x > 0 for x in deltas),
            'tied': sum(x == 0 for x in deltas),
            'negative': sum(x < 0 for x in deltas),
            'positive_task_seed_means': sum(
                rates(table, (t,), seeds=(i,))['gain_pp'][arm] > 0
                for t, i in product(TASKS, SEEDS)),
        }
    pair = ('New background', 'Mixed')
    groups = {'All six': SETTINGS, 'New background': pair[:1], 'Mixed': pair[1:],
              'Both': pair, 'Other four': tuple(s for s in SETTINGS if s not in pair)}
    sensitivity = {}
    for name, tasks in [('All tasks', TASKS), ('Without Bell', tuple(t for t in TASKS if t != 'Bell'))]:
        sensitivity[name] = {
            label: {**rates(table, tasks, group),
                    'gain_pp_by_seed': [rates(table, tasks, group, (i,))['gain_pp'] for i in SEEDS]}
            for label, group in groups.items()
        }
    return {
        'overall': rates(table),
        'by_setting': {s: rates(table, settings=(s,)) for s in SETTINGS},
        'by_task': {t: rates(table, (t,)) for t in TASKS},
        'omit_one_task': {t: rates(table, tuple(x for x in TASKS if x != t)) for t in TASKS},
        'task_setting': cells,
        'directions': comparisons,
        'post_hoc': sensitivity,
        'post_hoc_vs_2d_plus': {group: sensitivity_line(rows) for group, rows in sensitivity.items()},
        'human_audit': human_audit(),
    }


def display(data):
    full = data['overall']
    print('RoboTwin success, equally weighted tasks and settings')
    for arm, count in full['successes'].items():
        print(f"{arm:20} {count:4}/{full['trials_per_arm']}  {full['success_pct'][arm]:5.1f}%")
    for arm, d in data['directions'].items():
        print(f"\nVerified minus {arm} (percentage points)")
        print(' ' * 10 + ''.join(f'{s:>11}' for s in ('Clean', 'Lighting', 'Strong', 'Background', 'Robot', 'Mixed', 'Mean')))
        for task in TASKS:
            row = [*data['task_setting'][task].values(), data['by_task'][task]]
            print(f'{task:10}' + ''.join(f"{r['gain_pp'][arm]:+11.1f}" for r in row))
        row = [*data['by_setting'].values(), full]
        print('Mean      ' + ''.join(f"{r['gain_pp'][arm]:+11.1f}" for r in row))
        omit = [r['gain_pp'][arm] for r in data['omit_one_task'].values()]
        print(f"Positive in {d['positive']}/24 cells and {d['positive_task_seed_means']}/12 task-seed means")
        print(f"Leave-one-task-out range {min(omit):+.1f} to {max(omit):+.1f} points")
    print('\nPost hoc sensitivity, Verified minus each control (percentage points)')
    print('Group             Settings          Trials/arm   Unverified    2D Aug+     vs 2D Aug+ by seed')
    for group, settings in data['post_hoc'].items():
        for label, result in settings.items():
            pp = result['gain_pp']
            seeded = '  '.join(f"{x['2D Aug+']:+5.1f}" for x in result['gain_pp_by_seed'])
            print(f"{group:18}{label:17}{result['trials_per_arm']:10}"
                  f"{pp['Unverified']:+13.1f}{pp['2D Aug+']:+11.1f}    {seeded}")
    print('\nPost hoc setting mix, Verified minus 2D Aug+ (percentage points)')
    print('q is the combined weight on New background and Mixed. The other four share 1 - q.')
    print('Equal weights within each group. Crossings describe these data only.')
    for group, line in data['post_hoc_vs_2d_plus'].items():
        q = line['zero_q']
        crossing = f"{100*q:.1f}%" if q is not None else 'none'
        print(f"{group:18} q = 0  {line['gain_pp_q0']:+5.1f}    q = 1  {line['gain_pp_q1']:+5.1f}"
              f"    zero at q = {crossing}")
    print('\nSeparate human audit, design-weighted estimates')
    h = data['human_audit']
    print(f"Action incompatibility  {h['incompatible_before_pct']:.1f}% to {h['incompatible_after_pct']:.1f}%")
    print(f"Joint qualification     {h['joint_before_pct']:.1f}% to {h['joint_precision_pct']:.1f}%"
          f" ({h['joint_change_pp']:+.1f} points)")
    print(f"Joint recall            {h['joint_recall_pct']:.1f}%")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true', help='Print all counts and estimates in JSON.')
    args = parser.parse_args()
    results = report()
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
    else:
        display(results)

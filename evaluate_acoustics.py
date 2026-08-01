#!/usr/bin/env python3
"""Measure acoustic-score separation without granting it cut authority."""

import argparse
import json
import os
import statistics
import sys

import common
import regression

HERE = os.path.dirname(os.path.abspath(__file__))


def overlap_fraction(unit, ranges):
    span = max(.001, unit['end'] - unit['start'])
    return regression.length(regression.intersection(
        [(unit['start'], unit['end'])], ranges)) / span


def auc(positive, negative):
    if not positive or not negative:
        return None
    wins = sum(1 if p > n else .5 if p == n else 0 for p in positive for n in negative)
    return wins / float(len(positive) * len(negative))


def mean(values):
    return statistics.mean(values) if values else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ids', nargs='+')
    args = ap.parse_args()
    cfg = common.load_config()
    baselines = common.read_json(os.path.join(HERE, 'regression_baselines.json'))
    for episode_id in args.ids:
        evidence = common.read_json(os.path.join(
            common.work_dir(cfg, episode_id), 'roughcut-evidence.json'))
        units = evidence['alignment']['units']
        metrics = {x['unit_id']: x for x in evidence['audio']['unit_metrics']}
        baseline = baselines[episode_id]
        bad_ranges = [tuple(x['range']) for x in baseline['must_remove']
                      if x['kind'] == 'detectable']
        survive = [tuple(x['range']) for x in baseline.get('must_survive', [])]
        bad, unlabeled, protected = [], [], []
        for unit in units:
            score = metrics[unit['id']]['performance_break_score']
            if overlap_fraction(unit, bad_ranges) >= .5:
                bad.append(score)
            elif overlap_fraction(unit, survive) >= .5:
                protected.append(score)
            else:
                unlabeled.append(score)
        value = auc(bad, unlabeled)
        print('%s: labeled bad n=%d mean=%s; unlabeled n=%d mean=%s; '
              'must-survive n=%d mean=%s; bad-vs-unlabeled AUC=%s'
              % (episode_id, len(bad), '%.3f' % mean(bad) if bad else 'n/a',
                 len(unlabeled), '%.3f' % mean(unlabeled) if unlabeled else 'n/a',
                 len(protected), '%.3f' % mean(protected) if protected else 'n/a',
                 '%.3f' % value if value is not None else 'n/a'))
    return 0


if __name__ == '__main__':
    sys.exit(main())

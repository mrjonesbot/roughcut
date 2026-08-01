#!/usr/bin/env python3
"""Ablate time-indexed visual anomaly evidence against labeled ranges."""

import argparse
import os
import statistics

import common
import evaluate_acoustics

HERE = os.path.dirname(os.path.abspath(__file__))


def inside(time, ranges):
    return any(a <= time <= b for a, b in ranges)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ids', nargs='+')
    args = ap.parse_args()
    cfg = common.load_config()
    baselines = common.read_json(os.path.join(HERE, 'regression_baselines.json'))
    for episode_id in args.ids:
        evidence = common.read_json(os.path.join(
            common.work_dir(cfg, episode_id), 'roughcut-evidence.json'))
        baseline = baselines[episode_id]
        bad_ranges = [tuple(x['range']) for x in baseline['must_remove']
                      if x['kind'] == 'detectable']
        survive = [tuple(x['range']) for x in baseline.get('must_survive', [])]
        bad, unlabeled, protected = [], [], []
        for frame in evidence['visual'].get('observations', []):
            score = frame['visual_anomaly_score']
            if inside(frame['time'], bad_ranges):
                bad.append(score)
            elif inside(frame['time'], survive):
                protected.append(score)
            else:
                unlabeled.append(score)
        auc = evaluate_acoustics.auc(bad, unlabeled)
        mean = lambda x: '%.3f' % statistics.mean(x) if x else 'n/a'
        print('%s: bad frames=%d mean=%s; unlabeled=%d mean=%s; '
              'must-survive=%d mean=%s; AUC=%s'
              % (episode_id, len(bad), mean(bad), len(unlabeled), mean(unlabeled),
                 len(protected), mean(protected), '%.3f' % auc if auc is not None else 'n/a'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

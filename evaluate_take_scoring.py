#!/usr/bin/env python3
"""Ablate rejected traversal evidence against tuning and held-out labels."""

import argparse
import os

import common
import regression

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ids', nargs='+')
    args = ap.parse_args()
    cfg = common.load_config()
    baselines = common.read_json(os.path.join(HERE, 'regression_baselines.json'))
    for episode_id in args.ids:
        evidence = common.read_json(os.path.join(
            common.work_dir(cfg, episode_id), 'roughcut-evidence.json'))
        traversals = evidence.get('take_scoring', {}).get('rejected_traversals', [])
        spans = [(x['start'], x['end']) for x in traversals]
        result = regression.evaluate(baselines[episode_id], spans, spans)
        targets = [tuple(x['range']) for x in baselines[episode_id]['must_remove']
                   if x['kind'] == 'detectable']
        labeled_overlap = regression.length(regression.intersection(spans, targets))
        total = regression.length(spans)
        print('%s: %d rejected traversals / %.2fs; range recall %d/%d; '
              'seconds recall %.1f%%; labeled precision lower-bound %.1f%%; violations %d'
              % (episode_id, len(spans), total, result['caught_ranges'],
                 result['total_ranges'], 100 * result['seconds_recall'],
                 100 * labeled_overlap / total if total else 0,
                 len(result['violations'])))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

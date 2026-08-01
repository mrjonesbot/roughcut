#!/usr/bin/env python3
"""Ablate script-alignment residue against tuning and held-out labels."""

import argparse
import json
import os
import sys

import common
import regression

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ids', nargs='+')
    args = ap.parse_args()
    cfg = common.load_config()
    with open(os.path.join(HERE, 'regression_baselines.json')) as f:
        baselines = json.load(f)
    for episode_id in args.ids:
        path = os.path.join(common.work_dir(cfg, episode_id), 'roughcut-evidence.json')
        evidence = common.read_json(path)
        alignment = evidence.get('alignment', {})
        if not alignment.get('units'):
            print('%s: no alignment evidence' % episode_id)
            continue
        residue = [(alignment['units'][i]['start'], alignment['units'][i]['end'])
                   for i in alignment['residue_unit_ids']]
        result = regression.evaluate(baselines[episode_id], residue, residue)
        print('%s: beat coverage %.1f%%; residue %d units / %.2fs; '
              'label range recall %d/%d; label seconds recall %.1f%%; survive violations %d'
              % (episode_id, 100 * alignment['coverage'], len(residue),
                 regression.length(residue), result['caught_ranges'], result['total_ranges'],
                 100 * result['seconds_recall'], len(result['violations'])))
    return 0


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""Evaluate cut manifests against tuning-gold and held-out partial labels."""

import argparse
import hashlib
import json
import os
import sys

import common

HERE = os.path.dirname(os.path.abspath(__file__))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def length(regions):
    return sum(b - a for a, b in common.merge_regions(regions))


def intersection(left, right):
    out = []
    for a, b in common.merge_regions(left):
        for c, d in common.merge_regions(right):
            if min(b, d) > max(a, c):
                out.append((max(a, c), min(b, d)))
    return common.merge_regions(out)


def subtract(left, right):
    out = []
    for a, b in common.merge_regions(left):
        cursor = a
        for c, d in common.merge_regions(right):
            if d <= cursor or c >= b:
                continue
            if c > cursor:
                out.append((cursor, min(c, b)))
            cursor = max(cursor, d)
        if cursor < b:
            out.append((cursor, b))
    return common.merge_regions(out)


def evaluate(baseline, predicted, content_predicted=None,
             range_threshold=.90, survive_tolerance=.05):
    detectable = [x for x in baseline.get('must_remove', []) if x['kind'] == 'detectable']
    editorial = [x for x in baseline.get('must_remove', []) if x['kind'] == 'editorial']
    target = [tuple(x['range']) for x in detectable]
    merged_target = common.merge_regions(target)
    caught_seconds = length(intersection(target, predicted))
    target_seconds = length(merged_target)
    caught_ranges, misses = 0, []
    for item in detectable:
        region = [tuple(item['range'])]
        coverage = length(intersection(region, predicted)) / length(region)
        if coverage >= range_threshold:
            caught_ranges += 1
        else:
            misses.append((item, coverage))

    content_predicted = predicted if content_predicted is None else content_predicted
    violations = []
    for item in baseline.get('must_survive', []):
        overlap = length(intersection([tuple(item['range'])], content_predicted))
        if overlap > survive_tolerance:
            violations.append((item, overlap))
    return {
        'caught_ranges': caught_ranges, 'total_ranges': len(detectable),
        'seconds_recall': caught_seconds / target_seconds if target_seconds else 1.0,
        'caught_seconds': caught_seconds, 'target_seconds': target_seconds,
        'misses': misses, 'violations': violations, 'editorial_count': len(editorial),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ids', nargs='+')
    ap.add_argument('--cuts', help='manifest override; valid with one id')
    args = ap.parse_args()
    if args.cuts and len(args.ids) != 1:
        raise SystemExit('--cuts is valid with exactly one episode')

    cfg = common.load_config()
    with open(os.path.join(HERE, 'regression_baselines.json')) as f:
        baselines = json.load(f)
    failed = False
    for episode_id in args.ids:
        baseline = baselines.get(episode_id)
        if not baseline:
            print('%s: no labels' % episode_id)
            failed = True
            continue
        episode = common.episode_dir(cfg, episode_id)
        if baseline.get('approved_sha256'):
            actual = sha256(os.path.join(episode, 'roughcut.mp4'))
            if actual != baseline['approved_sha256']:
                raise SystemExit('IMMUTABLE BASELINE CHANGED: %s' % episode_id)
            print('%s immutable artifact: PASS (%s)' % (episode_id, actual[:12]))
        candidate_path = args.cuts or os.path.join(common.work_dir(cfg, episode_id), 'cuts.json')
        doc = common.read_json(candidate_path)
        active = common.active_cuts(doc)
        predicted = [common.cut_region(c) for c in active]
        timing_only = {'head', 'tail', 'silence', 'filler', 'short_island', 'manual'}
        content_predicted = [common.cut_region(c) for c in active
                             if c.get('reason') not in timing_only]
        result = evaluate(baseline, predicted, content_predicted)
        print('%s [%s]: range recall %d/%d; merged-seconds recall %.1f%% (%.2f/%.2fs); '
              '%d editorial range(s) excluded'
              % (episode_id, baseline['role'], result['caught_ranges'],
                 result['total_ranges'], 100 * result['seconds_recall'],
                 result['caught_seconds'], result['target_seconds'],
                 result['editorial_count']))
        for item, coverage in result['misses']:
            print('  MISS %.1f%%  %.3f-%.3f  %s'
                  % (100 * coverage, item['range'][0], item['range'][1], item['label']))
        for item, overlap in result['violations']:
            print('  MUST-SURVIVE VIOLATION %.2fs  %.3f-%.3f  %s'
                  % (overlap, item['range'][0], item['range'][1], item['label']))
        if result['violations'] or result['caught_ranges'] != result['total_ranges']:
            failed = True
    return 2 if failed else 0


if __name__ == '__main__':
    sys.exit(main())

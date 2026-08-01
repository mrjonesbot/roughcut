"""Fuse deterministic evidence into a ranked, shadow-only residue review queue."""

import statistics


def overlaps(span, protected):
    return any(span[0] < end and span[1] > start for start, end in protected)


def contiguous_groups(ids):
    groups = []
    for unit_id in sorted(set(ids)):
        if not groups or unit_id != groups[-1][-1] + 1:
            groups.append([])
        groups[-1].append(unit_id)
    return groups


def _mean(rows, key, default=0.0):
    values = [x.get(key) for x in rows if x.get(key) is not None]
    return statistics.mean(values) if values else default


def _candidate(unit_ids, units, acoustics, visuals, sources, cfg, protected):
    selected = [units[x] for x in unit_ids]
    acoustic = [acoustics.get(x, {}) for x in unit_ids]
    visual = [visuals.get(x, {}) for x in unit_ids]
    incomplete = sum(not x['complete'] for x in selected) / float(len(selected))
    break_score = _mean(acoustic, 'performance_break_score')
    off_camera = _mean(visual, 'off_camera_score')
    asr = _mean(selected, 'asr_score', .5)
    duration = selected[-1]['end'] - selected[0]['start']
    source_bonus = cfg['take_rejection_bonus'] if 'take_rejection' in sources else 0.0
    score = (cfg['incomplete_weight'] * incomplete
             + cfg['break_weight'] * break_score
             + cfg['visual_weight'] * off_camera
             + cfg['low_asr_weight'] * (1.0 - asr)
             + cfg['duration_weight'] * min(1.0, duration / cfg['long_span_seconds'])
             + source_bonus)
    span = (selected[0]['start'], selected[-1]['end'])
    conflict = overlaps(span, protected)
    return {
        'start': round(span[0], 3), 'end': round(span[1], 3),
        'unit_ids': unit_ids, 'sources': sorted(sources),
        'review_score': round(min(1.0, score), 5),
        'review_recommended': score >= cfg['review_threshold'] and not conflict,
        'protected_conflict': conflict,
        'features': {
            'incomplete_fraction': round(incomplete, 5),
            'mean_break_score': round(break_score, 5),
            'mean_off_camera_score': round(off_camera, 5),
            'mean_asr_score': round(asr, 5), 'duration': round(duration, 3),
        },
        'reason': 'ranked residue evidence; shadow only',
    }


def analyze(alignment, take_scoring, acoustic_metrics, visual_metrics, protected_ranges, cfg):
    units = {x['id']: x for x in alignment.get('units', [])}
    acoustics = {x['unit_id']: x for x in acoustic_metrics}
    visuals = {x['unit_id']: x for x in visual_metrics}
    protected = [(x['start'], x['end']) if isinstance(x, dict) else tuple(x)
                 for x in protected_ranges]
    proposed = {}
    for traversal in take_scoring.get('rejected_traversals', []):
        ids = tuple(traversal['unit_ids'])
        proposed.setdefault(ids, set()).add('take_rejection')
    for group in contiguous_groups(alignment.get('residue_unit_ids', [])):
        proposed.setdefault(tuple(group), set()).add('alignment_residue')
    candidates = [_candidate(list(ids), units, acoustics, visuals, sources, cfg, protected)
                  for ids, sources in proposed.items() if ids and all(x in units for x in ids)]
    candidates.sort(key=lambda x: (-x['review_score'], x['start']))
    return {
        'algorithm': 'deterministic-residue-fusion-v1',
        'authority': 'shadow_only',
        'candidates': candidates,
        'recommended': [x for x in candidates if x['review_recommended']],
    }

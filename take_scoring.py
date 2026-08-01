"""Score multi-unit delivery groups and between-beat performance residue."""

import statistics


def candidate_value(node, unit, acoustic, max_start, cfg):
    value = node['score']
    value += cfg['complete_bonus'] if unit['complete'] else 0.0
    if unit['asr_score'] is not None:
        value += cfg['asr_weight'] * unit['asr_score']
    value += cfg['acoustic_weight'] * (1.0 - acoustic.get('performance_break_score', .5))
    value += cfg['recency_weight'] * unit['start'] / max(1.0, max_start)
    return value


def groups_for_beat(candidates, units, cfg):
    groups = []
    for candidate in sorted(candidates, key=lambda x: x['unit']):
        unit = units[candidate['unit']]
        if (not groups or candidate['unit'] != groups[-1][-1]['unit'] + 1 or
                unit['start'] - units[groups[-1][-1]['unit']]['end'] > cfg['group_max_gap']):
            groups.append([])
        groups[-1].append(candidate)
    return groups


def group_record(beat, group, units):
    ids = [x['unit'] for x in group]
    return {
        'beat': beat, 'unit_ids': ids, 'start': units[ids[0]]['start'],
        'end': units[ids[-1]]['end'],
        'take_score': round(statistics.mean(x['take_score'] for x in group), 6),
        'complete': units[ids[-1]]['complete'],
    }


def score(alignment, acoustic_metrics, cfg):
    units = {x['id']: x for x in alignment['units']}
    acoustics = {x['unit_id']: x for x in acoustic_metrics}
    max_start = max((x['start'] for x in alignment['units']), default=1.0)
    candidates = []
    for node in alignment.get('candidates', []):
        unit = units[node['unit']]
        value = candidate_value(node, unit, acoustics.get(node['unit'], {}), max_start, cfg)
        candidates.append(dict(node, take_score=round(value, 6)))

    by_beat = {}
    for candidate in candidates:
        by_beat.setdefault(candidate['beat'], []).append(candidate)
    keepers, rejected = [], []
    for beat, alternatives in sorted(by_beat.items()):
        groups = [group_record(beat, x, units)
                  for x in groups_for_beat(alternatives, units, cfg)]
        groups.sort(key=lambda x: (x['take_score'], x['complete'], x['start']))
        keeper = groups[-1]
        keepers.append(keeper)
        for rejected_group in groups[:-1]:
            if rejected_group['end'] <= keeper['start']:
                rejected_group['end'] = min(
                    rejected_group['end'], keeper['start'] - cfg['boundary_pad'])
            elif rejected_group['start'] >= keeper['end']:
                rejected_group['start'] = max(
                    rejected_group['start'], keeper['end'] + cfg['boundary_pad'])
            rejected.append(rejected_group)

    # Speech stranded between keepers for consecutive script beats is performance
    # residue, not automatically a cut. It is especially valuable when ASR could
    # not confidently map a heavily reworded or malformed attempt.
    gap_residue = []
    ordered = sorted(keepers, key=lambda x: x['beat'])
    keeper_ids = {i for group in keepers for i in group['unit_ids']}
    for left, right in zip(ordered, ordered[1:]):
        if right['beat'] != left['beat'] + 1:
            continue
        between = [u for u in units.values()
                   if u['id'] not in keeper_ids and u['start'] >= left['end']
                   and u['end'] <= right['start']]
        if not between or right['start'] - left['end'] < cfg['residue_min_span']:
            continue
        incomplete = sum(not u['complete'] for u in between) / float(len(between))
        break_mean = statistics.mean(
            acoustics.get(u['id'], {}).get('performance_break_score', 0) for u in between)
        if incomplete < cfg['residue_min_incomplete_fraction'] and break_mean < cfg['residue_min_break_score']:
            continue
        gap_residue.append({
            'unit_ids': [u['id'] for u in between], 'start': between[0]['start'],
            'end': between[-1]['end'], 'between_beats': [left['beat'], right['beat']],
            'incomplete_fraction': round(incomplete, 4),
            'mean_break_score': round(break_mean, 4),
            'reason': 'unselected performance between consecutive keeper beats; shadow only',
        })
    rejected_traversals = [dict(x, reason='lower-scoring take group; shadow only')
                           for x in rejected] + gap_residue
    return {
        'algorithm': 'multi-unit-beat-groups-v2', 'keepers': keepers,
        'rejected_groups': rejected, 'gap_residue': gap_residue,
        'rejected_traversals': rejected_traversals,
    }

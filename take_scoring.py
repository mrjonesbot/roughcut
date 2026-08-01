"""Score alternative delivered takes using transcript, alignment and acoustics."""

import statistics


def score(alignment, acoustic_metrics, cfg):
    units = {x['id']: x for x in alignment['units']}
    acoustics = {x['unit_id']: x for x in acoustic_metrics}
    candidates = []
    max_start = max((x['start'] for x in alignment['units']), default=1.0)
    for node in alignment.get('candidates', []):
        unit = units[node['unit']]
        acoustic = acoustics.get(node['unit'], {})
        value = node['score']
        value += cfg['complete_bonus'] if unit['complete'] else 0.0
        if unit['asr_score'] is not None:
            value += cfg['asr_weight'] * unit['asr_score']
        value += cfg['acoustic_weight'] * (1.0 - acoustic.get('performance_break_score', .5))
        value += cfg['recency_weight'] * unit['start'] / max(1.0, max_start)
        candidates.append(dict(node, take_score=round(value, 6)))

    by_beat = {}
    for candidate in candidates:
        by_beat.setdefault(candidate['beat'], []).append(candidate)
    keepers, rejected = [], []
    for beat, alternatives in sorted(by_beat.items()):
        alternatives.sort(key=lambda x: (x['take_score'], x['unit']))
        keepers.append(alternatives[-1])
        rejected.extend(alternatives[:-1])

    keeper_units = {x['unit'] for x in keepers}
    rejected_units = sorted({x['unit'] for x in rejected} - keeper_units)
    traversals = []
    current = []
    for unit_id in rejected_units:
        unit = units[unit_id]
        if current:
            prior = units[current[-1]]
            if (unit_id != current[-1] + 1 or
                    unit['start'] - prior['end'] > cfg['traversal_max_gap']):
                traversals.append(current)
                current = []
        current.append(unit_id)
    if current:
        traversals.append(current)

    scored_traversals = []
    for ids in traversals:
        related = [x for x in rejected if x['unit'] in ids]
        scored_traversals.append({
            'unit_ids': ids, 'start': units[ids[0]]['start'], 'end': units[ids[-1]]['end'],
            'beats': sorted({x['beat'] for x in related}),
            'mean_take_score': round(statistics.mean(x['take_score'] for x in related), 6),
            'reason': 'lower-scoring alternative delivery; shadow evidence only',
        })
    return {
        'algorithm': 'per-beat-multimodal-keeper-v1',
        'keepers': keepers, 'rejected': rejected,
        'rejected_traversals': scored_traversals,
    }

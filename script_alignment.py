"""Deterministic global alignment of delivered units to teleprompter beats."""

import difflib

import analyze


def unit_record(unit, index):
    text = analyze.text_of(unit)
    scores = [w.get('score') for w in unit if w.get('score') is not None]
    return {
        'id': index, 'start': unit[0]['start'], 'end': unit[-1]['end'],
        'text': text, 'tokens': analyze.content_tokens(text),
        'asr_score': sum(scores) / len(scores) if scores else None,
        'complete': text.rstrip().endswith(('.', '?', '!')),
    }


def match_score(tokens, beat_tokens):
    if not tokens or not beat_tokens:
        return 0.0
    shared = len(set(tokens) & set(beat_tokens))
    if shared < 2:
        return 0.0
    containment = shared / float(max(1, min(len(set(tokens)), len(set(beat_tokens)))))
    sequence = difflib.SequenceMatcher(None, tokens, beat_tokens).ratio()
    return .60 * containment + .40 * sequence


def align(words, beats, cfg):
    units = [unit_record(x, i) for i, x in enumerate(
        analyze.speech_units(words, cfg['alignment_unit_gap'], min_content=2))]
    nodes = []
    for unit in units:
        candidates = []
        for beat in beats:
            score = match_score(unit['tokens'], beat['tokens'])
            if score >= cfg['alignment_min_score']:
                quality = score
                quality += cfg['alignment_complete_bonus'] if unit['complete'] else 0
                if unit['asr_score'] is not None:
                    quality += cfg['alignment_asr_weight'] * unit['asr_score']
                candidates.append((quality, score, beat['id']))
        for quality, score, beat_id in sorted(candidates, reverse=True)[:cfg['alignment_candidates_per_unit']]:
            nodes.append({'unit': unit['id'], 'beat': beat_id,
                          'quality': quality, 'score': score})

    # Maximum-weight path with strictly increasing unit and beat indices. Repeated
    # deliveries compete for the same beat instead of both becoming authoritative.
    best, previous = [], []
    for i, node in enumerate(nodes):
        value, parent = node['quality'], None
        for j, prior in enumerate(nodes[:i]):
            if prior['unit'] < node['unit'] and prior['beat'] < node['beat']:
                candidate = best[j] + node['quality']
                if candidate > value:
                    value, parent = candidate, j
        best.append(value)
        previous.append(parent)
    selected_nodes = []
    if nodes:
        cursor = max(range(len(nodes)), key=lambda i: best[i])
        while cursor is not None:
            selected_nodes.append(nodes[cursor])
            cursor = previous[cursor]
        selected_nodes.reverse()
    selected_units = {x['unit'] for x in selected_nodes}
    matched_units = {x['unit'] for x in nodes if x['score'] >= cfg['alignment_residue_score']}
    residue = sorted(matched_units - selected_units)
    return {
        'algorithm': 'strict-monotonic-max-weight-v1',
        'units': units,
        'candidates': nodes,
        'selected': selected_nodes,
        'residue_unit_ids': residue,
        'coverage': len({x['beat'] for x in selected_nodes}) / float(max(1, len(beats))),
    }

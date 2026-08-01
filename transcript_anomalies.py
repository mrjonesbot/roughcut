"""Detect timing evidence that an aligned transcript is not acoustically literal."""

import re
import statistics


def seconds_per_character(words, cfg):
    rows = []
    for word in words:
        chars = len(re.sub(r'[^A-Za-z0-9]', '', word['w']))
        if not chars:
            continue
        duration = max(0.0, word['end'] - word['start'])
        rows.append((word, duration, duration / chars))
    baseline = [spc for _, duration, spc in rows
                if duration <= cfg['spc_baseline_max_duration']]
    median = statistics.median(baseline) if baseline else 0.0
    anomalies = []
    for word, duration, spc in rows:
        ratio = spc / median if median else 0.0
        if duration >= cfg['spc_min_duration'] and ratio >= cfg['spc_ratio_threshold']:
            anomalies.append({
                'word': word['w'], 'start': word['start'], 'end': word['end'],
                'duration': round(duration, 5),
                'seconds_per_character': round(spc, 5),
                'median_ratio': round(ratio, 2),
                'reason': 'alignment timing anomaly; evidence only',
            })
    anomalies.sort(key=lambda x: (-x['median_ratio'], x['start']))
    return {'median_seconds_per_character': round(median, 6), 'anomalies': anomalies}


def witness_spans(passes, cfg):
    spans = []
    for item in passes:
        for anomaly in item.get('anomalies', [])[:cfg['ctc_max_regions_per_pass']]:
            spans.append((max(0.0, anomaly['start'] - cfg['ctc_region_padding']),
                          anomaly['end'] + cfg['ctc_region_padding']))
    spans.sort()
    merged = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return [[round(a, 3), round(b, 3)] for a, b in merged[:cfg['ctc_max_regions']]]

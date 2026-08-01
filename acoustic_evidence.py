"""Deterministic per-delivery acoustic measurements from source PCM."""

import array
import math
import os
import subprocess
import tempfile
import wave


def dbfs(values):
    if not values:
        return -120.0
    power = sum(float(x) * x for x in values) / len(values)
    return max(-120.0, 20.0 * math.log10(max(1.0, math.sqrt(power)) / 32768.0))


def zero_crossing_rate(values):
    if len(values) < 2:
        return 0.0
    crossings = sum(1 for a, b in zip(values, values[1:]) if (a < 0) != (b < 0))
    return crossings / float(len(values) - 1)


def nearest_gap(start, end, units, index):
    before = start - units[index - 1]['end'] if index else start
    after = units[index + 1]['start'] - end if index + 1 < len(units) else 0.0
    return max(0.0, before), max(0.0, after)


def measure_pcm(samples, rate, units, cfg):
    out = []
    edge = int(rate * cfg['edge_window_seconds'])
    for i, unit in enumerate(units):
        a, b = max(0, int(unit['start'] * rate)), min(len(samples), int(unit['end'] * rate))
        values = samples[a:b]
        head, tail = values[:edge], values[-edge:]
        overall, head_db, tail_db = dbfs(values), dbfs(head), dbfs(tail)
        peak = max((abs(x) for x in values), default=0) / 32768.0
        peak_db = 20 * math.log10(max(1.0 / 32768.0, peak))
        before, after = nearest_gap(unit['start'], unit['end'], units, i)
        abrupt = max(0.0, min(1.0, (tail_db - overall + 6.0) / 12.0))
        pause = min(1.0, after / cfg['long_gap_seconds'])
        performance_break = .55 * pause + .45 * abrupt
        out.append({
            'unit_id': unit['id'], 'rms_dbfs': round(overall, 3),
            'head_rms_dbfs': round(head_db, 3), 'tail_rms_dbfs': round(tail_db, 3),
            'peak_dbfs': round(peak_db, 3),
            'crest_db': round(peak_db - overall, 3),
            'zero_crossing_rate': round(zero_crossing_rate(values), 6),
            'gap_before': round(before, 3), 'gap_after': round(after, 3),
            'abrupt_end_score': round(abrupt, 4),
            'performance_break_score': round(performance_break, 4),
        })
    return out


def analyze_source(source, units, cfg):
    with tempfile.TemporaryDirectory(prefix='roughcut-acoustic-') as tmp:
        wav_path = os.path.join(tmp, 'audio.wav')
        subprocess.check_call([
            'ffmpeg', '-y', '-v', 'error', '-i', source, '-map', '0:a:0',
            '-ar', str(cfg['sample_rate']), '-ac', '1', '-c:a', 'pcm_s16le', wav_path,
        ])
        with wave.open(wav_path, 'rb') as wav:
            rate = wav.getframerate()
            samples = array.array('h')
            samples.frombytes(wav.readframes(wav.getnframes()))
        return measure_pcm(samples, rate, units, cfg)

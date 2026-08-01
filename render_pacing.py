#!/usr/bin/env python3
"""Render a second candidate containing only high-confidence pacing trims.

The normal candidate remains the content-safe 95% edit. This stage reads its
independent QA transcript, shortens only conspicuously long between-word gaps,
and writes a separate artifact for an editorial A/B decision.
"""

import argparse
import hashlib
import os
import subprocess
import sys

import common


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def strong_suggestions(words, minimum_gap=1.1, retained_gap=.30):
    """Return conservative output-time trims, never touching spoken words."""
    suggestions = []
    shoulder = retained_gap / 2.0
    for before, after in zip(words, words[1:]):
        gap = after['start'] - before['end']
        # A long hesitation inside a thought may be expressive or may expose a
        # transcript problem. Strong pacing trims are restricted to completed
        # thoughts; everything else remains a subjective review suggestion.
        if (gap < minimum_gap or gap <= retained_gap
                or not before.get('w', '').rstrip().endswith(('.', '?', '!'))):
            continue
        suggestions.append({
            'start': before['end'] + shoulder,
            'end': after['start'] - shoulder,
            'original_gap': gap,
            'retained_gap': retained_gap,
            'before': before['w'],
            'after': after['w'],
            'strength': 'strong',
            'reason': 'long speech-free pacing gap',
        })
    return suggestions


def kept_segments(duration, suggestions):
    cursor, segments = 0.0, []
    for item in suggestions:
        if item['start'] > cursor:
            segments.append((cursor, item['start']))
        cursor = max(cursor, item['end'])
    if cursor < duration:
        segments.append((cursor, duration))
    return segments


def filter_graph(segments):
    chains, joined = [], []
    for i, (start, end) in enumerate(segments):
        chains.append('[0:v]trim=start=%.6f:end=%.6f,setpts=PTS-STARTPTS[v%d]'
                      % (start, end, i))
        chains.append('[0:a]atrim=start=%.6f:end=%.6f,asetpts=PTS-STARTPTS[a%d]'
                      % (start, end, i))
        joined.append('[v%d][a%d]' % (i, i))
    return ';'.join(chains) + ';' + ''.join(joined) + \
        'concat=n=%d:v=1:a=1[v][a]' % len(segments)


def probe_duration(path):
    return float(subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_entries', 'format=duration',
        '-of', 'default=noprint_wrappers=1:nokey=1', path,
    ]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('id')
    ap.add_argument('--crf', type=int, default=20)
    args = ap.parse_args()

    cfg = common.load_config()
    episode = common.episode_dir(cfg, args.id, create=True)
    work = common.work_dir(cfg, args.id, create=True)
    source = os.path.join(episode, 'roughcut-candidate.mp4')
    transcript = os.path.join(work, 'candidate-qa-words.json')
    output = os.path.join(episode, 'roughcut-pacing-candidate.mp4')
    report = os.path.join(work, 'pacing-suggestions.json')
    if not os.path.exists(source):
        raise SystemExit('No 95%% candidate: %s' % source)
    if not os.path.exists(transcript):
        raise SystemExit('No candidate transcript; run qa_candidate.py first: %s' % transcript)

    cached = common.read_json(transcript)
    if cached.get('candidate_sha256') != sha256(source):
        raise SystemExit('Candidate transcript is stale; rerun qa_candidate.py first.')
    pacing_cfg = cfg.get('pacing', {})
    suggestions = strong_suggestions(
        cached.get('words', []),
        pacing_cfg.get('strong_gap_seconds', 1.1),
        pacing_cfg.get('retained_gap_seconds', .30),
    )
    duration = probe_duration(source)
    segments = kept_segments(duration, suggestions)
    common.write_json(report, {
        'id': args.id,
        'source_candidate': os.path.relpath(source, cfg['repo']),
        'source_candidate_sha256': sha256(source),
        'policy': 'strong_only',
        'suggestions': suggestions,
        'seconds_removed': sum(x['end'] - x['start'] for x in suggestions),
    })
    if not suggestions:
        subprocess.check_call(['cp', source, output])
    else:
        subprocess.check_call([
            'ffmpeg', '-y', '-v', 'warning', '-stats', '-i', source,
            '-filter_complex', filter_graph(segments), '-map', '[v]', '-map', '[a]',
            '-c:v', 'libx264', '-preset', 'fast', '-crf', str(args.crf),
            '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000',
            '-ac', '1', '-movflags', '+faststart', output,
        ])
    print('%d strong pacing trims (%.2fs) -> %s' % (
        len(suggestions), sum(x['end'] - x['start'] for x in suggestions),
        os.path.relpath(output, cfg['repo'])))
    print('report: %s' % os.path.relpath(report, cfg['repo']))


if __name__ == '__main__':
    sys.exit(main())

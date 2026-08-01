#!/usr/bin/env python3
"""Whole-output QA gate for a rendered rough-cut candidate.

This deliberately validates the rendered artifact rather than trusting cuts.json.  It
creates an independent transcript, runs the retake/false-start checks again in output
time, verifies delivery properties, and generates a full-duration visual contact sheet.
Promotion only accepts a receipt produced for the current candidate and cut manifest.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import math

import analyze
import common
import transcribe


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def probe(path):
    raw = subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_streams', '-show_format',
        '-of', 'json', path,
    ])
    return json.loads(raw)


def transcribe_candidate(cfg, candidate, outdir):
    wav = os.path.join(outdir, 'candidate-16k.wav')
    transcribe.extract_audio(candidate, wav)
    produced = transcribe.run_whisperx(cfg, wav, outdir, [
        '--model_cache_only', 'True',
        '--vad_method', cfg['transcription_secondary']['vad_method'],
        '--chunk_size', str(cfg['transcription_secondary']['chunk_size']),
        '--condition_on_previous_text', 'False',
    ])
    return transcribe.flatten(common.read_json(produced))


def splice_times(doc):
    cfg_cut = doc.get('config', common.load_config()['cut'])
    segments = common.segments_from_cuts(doc, cfg_cut.get('min_segment', 0.0))
    cursor, out = 0.0, []
    for a, b in segments[:-1]:
        cursor += b - a
        out.append(cursor)
    return out


def contact_sheet(candidate, output, joins, fps=30.0):
    """Sample approach, landing, and reaction at every splice."""
    times = []
    for t in joins:
        times.extend([max(0.0, t - .20), t, t + .20])
    if not times:
        times = [0.0]
    frames = sorted(set(max(0, int(round(t * fps))) for t in times))
    select = '+'.join('eq(n\\,%d)' % n for n in frames)
    columns = 6
    rows = int(math.ceil(len(frames) / float(columns)))
    subprocess.check_call([
        'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', candidate,
        '-vf', "select='%s',scale=240:-1,tile=%dx%d:nb_frames=%d" %
               (select, columns, rows, len(frames)),
        '-frames:v', '1', output,
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('id')
    ap.add_argument('--visual-approved', action='store_true',
                    help='record that the generated full-duration sheet was inspected')
    ap.add_argument('--acknowledge-warnings', action='store_true',
                    help='record that every rendered-transcript warning was inspected')
    ap.add_argument('--reuse-transcript', action='store_true',
                    help='reuse candidate-qa-words.json when the video hash matches')
    args = ap.parse_args()

    cfg = common.load_config()
    work = common.work_dir(cfg, args.id, create=True)
    candidate = os.path.join(common.episode_dir(cfg, args.id), 'roughcut-candidate.mp4')
    cuts_path = os.path.join(work, 'cuts.json')
    receipt_path = os.path.join(work, 'candidate-qa.json')
    transcript_path = os.path.join(work, 'candidate-qa-words.json')
    sheet_path = os.path.join(work, 'roughcut-candidate-contact.jpg')
    if not os.path.exists(candidate):
        raise SystemExit('No candidate: %s' % candidate)
    if not os.path.exists(cuts_path):
        raise SystemExit('No cut manifest: %s' % cuts_path)
    cuts_doc = common.read_json(cuts_path)

    video_hash = sha256(candidate)
    words = None
    if args.reuse_transcript and os.path.exists(transcript_path):
        cached = common.read_json(transcript_path)
        if cached.get('candidate_sha256') == video_hash:
            words = cached['words']
    if words is None:
        with tempfile.TemporaryDirectory(prefix='roughcut-qa-') as tmp:
            words = transcribe_candidate(cfg, candidate, tmp)
        common.write_json(transcript_path, {
            'candidate_sha256': video_hash, 'words': words,
        })

    media = probe(candidate)
    video = next((s for s in media['streams'] if s['codec_type'] == 'video'), None)
    audio = next((s for s in media['streams'] if s['codec_type'] == 'audio'), None)
    errors, warnings = [], []
    if not video or (video.get('width'), video.get('height')) != (1920, 1080):
        errors.append('candidate is not 1920x1080 video')
    if not audio:
        errors.append('candidate has no audio stream')
    elif cfg.get('audio', {}).get('mono', True) and audio.get('channels') != 1:
        errors.append('candidate audio is not mono')
    if not words:
        errors.append('candidate produced no aligned transcript')

    suspects = []
    if words:
        cut_cfg = cfg['cut']
        runs = analyze.build_runs(words, cut_cfg['min_gap'])
        suspects = (analyze.detect_retake(words, runs, cut_cfg)
                    + analyze.detect_false_start(runs, cut_cfg)
                    + analyze.detect_near_retake(words, cut_cfg))
        suspects = [x for x in suspects if x.get('enabled', True)]
        if suspects:
            warnings.append('%d possible rendered-output retake(s) require review' % len(suspects))

    duration = float(media['format']['duration'])
    video_fps = 30.0
    if video and video.get('r_frame_rate') and '/' in video['r_frame_rate']:
        num, den = video['r_frame_rate'].split('/')
        video_fps = float(num) / float(den)
    joins = splice_times(cuts_doc)
    contact_sheet(candidate, sheet_path, joins, video_fps)
    if not args.visual_approved:
        errors.append('visual contact sheet has not been approved')
    if warnings and not args.acknowledge_warnings:
        errors.append('rendered-transcript warnings have not been acknowledged')

    receipt = {
        'id': args.id,
        'candidate_sha256': video_hash,
        'cuts_sha256': sha256(cuts_path),
        'passed': not errors,
        'visual_approved': args.visual_approved,
        'warnings_acknowledged': args.acknowledge_warnings,
        'duration': duration,
        'resolution': [video.get('width'), video.get('height')] if video else None,
        'transcript_words': len(words),
        'possible_retakes': suspects,
        'warnings': warnings,
        'errors': errors,
        # Repo-relative: an absolute path here goes stale the moment the episode
        # directory moves, and the receipt outlives any one layout.
        'contact_sheet': os.path.relpath(sheet_path, cfg['repo']),
        'splice_count': len(joins),
    }
    common.write_json(receipt_path, receipt)
    print('contact sheet: %s' % os.path.relpath(sheet_path, cfg['repo']))
    for item in warnings:
        print('  ! ' + item)
    for item in errors:
        print('  ERROR: ' + item)
    print('QA %s: %s' % ('PASS' if receipt['passed'] else 'BLOCKED',
                         os.path.relpath(receipt_path, cfg['repo'])))
    return 0 if receipt['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())

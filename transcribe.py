#!/usr/bin/env python3
"""Stage 1 — raw take to word-level timestamps.

    /usr/bin/python3 roughcut/transcribe.py video-06b [--source raw/x.MOV] [--force]

Writes roughcut/<id>/words.json. Cached: a second run is a no-op without --force,
because this is the only slow stage in the pipeline (WhisperX on CPU, minutes).

Word-level timing is the whole point — cutting on segment boundaries clips word
onsets, which is what makes an auto-cut sound auto-cut.
"""

import argparse
import json
import os
import subprocess
import sys

import common


def extract_audio(source, wav):
    # WhisperX wants 16kHz mono; -map drops the camera's timecode stream, which
    # a wav container cannot carry (same reason remotion/scripts/transcribe.mjs maps).
    subprocess.check_call([
        'ffmpeg', '-y', '-v', 'error', '-i', source,
        '-map', '0:a:0', '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le', wav,
    ])


def run_whisperx(cfg, wav, outdir, extra=None):
    os.makedirs(outdir, exist_ok=True)
    binary = os.path.expanduser(cfg['whisperx'])
    cmd = [
        binary, wav,
        '--model', cfg['whisper_model'],
        '--language', 'en',
        '--device', cfg['whisper_device'],
        '--compute_type', cfg['whisper_compute_type'],
        '--output_format', 'json',
        '--output_dir', outdir,
    ]
    cmd += extra or []
    print('$ ' + ' '.join(cmd), flush=True)
    subprocess.check_call(cmd)

    produced = os.path.join(outdir, os.path.splitext(os.path.basename(wav))[0] + '.json')
    if not os.path.exists(produced):
        raise SystemExit('WhisperX wrote no JSON at %s' % produced)
    return produced


def flatten(raw):
    """WhisperX segments -> a flat word list.

    Alignment leaves some words without timestamps (numerals, symbols, anything the
    wav2vec2 model has no character for). Those are interpolated across the hole
    rather than dropped, so word indices stay dense and a cut can reference any word.
    """
    words = []
    for seg in raw.get('segments', []):
        for w in seg.get('words', []):
            text = (w.get('word') or '').strip()
            if not text:
                continue
            words.append({
                'w': text,
                'start': w.get('start'),
                'end': w.get('end'),
                'score': w.get('score'),
                'seg_end': seg.get('end'),
            })

    # Forward/backward fill the anchors, then spread the unaligned runs between them.
    known = [i for i, w in enumerate(words) if w['start'] is not None and w['end'] is not None]
    if not known:
        raise SystemExit('WhisperX returned no aligned words — check the audio track.')

    for i in range(known[0]):
        words[i]['start'] = words[i]['end'] = words[known[0]]['start']
    for i in range(known[-1] + 1, len(words)):
        words[i]['start'] = words[i]['end'] = words[known[-1]]['end']

    for a, b in zip(known, known[1:]):
        hole = b - a - 1
        if hole <= 0:
            continue
        t0, t1 = words[a]['end'], words[b]['start']
        step = (t1 - t0) / (hole + 1)
        for k in range(1, hole + 1):
            words[a + k]['start'] = t0 + step * (k - 1)
            words[a + k]['end'] = t0 + step * k

    out = []
    for i, w in enumerate(words):
        out.append({
            'i': i,
            'w': w['w'],
            'start': round(float(w['start']), 3),
            'end': round(float(w['end']), 3),
            'score': round(float(w['score']), 3) if w.get('score') is not None else None,
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('id', help='episode id, e.g. video-06b')
    ap.add_argument('--source', help='explicit path to the raw take')
    ap.add_argument('--force', action='store_true', help='re-transcribe even if cached')
    args = ap.parse_args()

    cfg = common.load_config()
    source = common.resolve_source(cfg, args.id, args.source)
    out = common.work_dir(cfg, args.id, create=True)
    words_path = os.path.join(out, 'words.json')

    if os.path.exists(words_path) and not args.force:
        doc = common.read_json(words_path)
        print('cached: %s (%d words) — --force to redo'
              % (os.path.relpath(words_path, cfg['repo']), len(doc['words'])))
        return

    probe = common.ffprobe(source)
    print('%s — %s @ %.4f fps, %d frames'
          % (os.path.relpath(source, cfg['repo']), common.fmt_long(probe['duration']),
             probe['fps'], probe['frames']))

    wav = os.path.join(out, 'audio-16k.wav')
    print('Extracting audio…', flush=True)
    extract_audio(source, wav)

    print('Transcribing with WhisperX (%s, %s)…'
          % (cfg['whisper_model'], cfg['whisper_device']), flush=True)
    primary_cache = os.path.join(out, 'roughcut-primary-words.json')
    if os.path.exists(primary_cache) and not args.force:
        words = common.read_json(primary_cache)['words']
        print('Reusing completed primary pass (%d words)…' % len(words), flush=True)
        produced = None
    else:
        produced = run_whisperx(cfg, wav, out, [
            '--condition_on_previous_text', 'False',
        ])
        words = flatten(common.read_json(produced))
        common.write_json(primary_cache, {'source': source, 'words': words})

    alternate_words = []
    consensus_words = []
    secondary = cfg.get('transcription_secondary', {})
    if secondary.get('enabled', False):
        print('Transcribing independent QA pass (%s VAD, %ss chunks)…'
              % (secondary['vad_method'], secondary['chunk_size']), flush=True)
        produced = run_whisperx(cfg, wav, out, [
            '--model_cache_only', 'True',
            '--vad_method', secondary['vad_method'],
            '--chunk_size', str(secondary['chunk_size']),
            '--condition_on_previous_text', 'False',
        ])
        alternate_words = flatten(common.read_json(produced))

    consensus = cfg.get('transcription_consensus', {})
    if consensus.get('enabled', False):
        print('Transcribing third consensus pass (%ss chunks)…'
              % consensus['chunk_size'], flush=True)
        produced = run_whisperx(cfg, wav, out, [
            '--model_cache_only', 'True', '--vad_method', consensus['vad_method'],
            '--chunk_size', str(consensus['chunk_size']),
            '--condition_on_previous_text', 'False',
        ])
        consensus_words.append(flatten(common.read_json(produced)))

    common.write_json(words_path, {
        'id': args.id,
        'source': source,
        'duration': probe['duration'],
        'frames': probe['frames'],
        'fps': probe['fps'],
        'fps_rational': probe['fps_rational'],
        'model': cfg['whisper_model'],
        'words': words,
        'alternate_words': alternate_words,
        'consensus_words': consensus_words,
    })

    if os.path.exists(wav):
        os.remove(wav)
    if produced and os.path.exists(produced):
        os.remove(produced)
    print('wrote %s — %d primary / %d alternate words, %s of speech'
          % (os.path.relpath(words_path, cfg['repo']), len(words),
             len(alternate_words),
             common.fmt_long(words[-1]['end'] - words[0]['start'])))


if __name__ == '__main__':
    sys.exit(main())

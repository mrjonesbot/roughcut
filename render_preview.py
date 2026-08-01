#!/usr/bin/env python3
"""Render cuts.json directly to a reviewable MP4 without changing Resolve."""

import argparse
import os
import subprocess
import sys

import common


def selection(segments):
    return '+'.join('between(t,%.6f,%.6f)' % (a, b) for a, b in segments)


def audio_graph(segments, audio_cfg):
    """atrim each range and concatenate it so the audio has no source-time gaps."""
    inputs = ''.join('[as%d]' % i for i in range(len(segments)))
    split = '[0:a:0]asplit=%d%s;' % (len(segments), inputs)
    trims = []
    outputs = []
    for i, (a, b) in enumerate(segments):
        out = 'at%d' % i
        trims.append('[as%d]atrim=start=%.6f:end=%.6f,asetpts=PTS-STARTPTS[%s]'
                     % (i, a, b, out))
        outputs.append('[%s]' % out)
    graph = split + ';'.join(trims) + ';' + ''.join(outputs) + \
        'concat=n=%d:v=0:a=1[acat]' % len(segments)
    downmix = 'aformat=channel_layouts=mono,' if audio_cfg.get('mono', True) else ''
    if not audio_cfg.get('enabled', True):
        return graph + ';[acat]%sanull[a]' % downmix
    comb = ''.join('bandreject=f=%d:t=h:w=%s,' %
                   (audio_cfg['comb_hum_hz'] * n, audio_cfg['comb_width_hz'])
                   for n in range(1, audio_cfg.get('comb_harmonics', 0) + 1))
    finishing = comb + (
        'highpass=f=%(highpass_hz)s,'
        'afftdn=nr=%(noise_reduction_db)s:nf=%(noise_floor_db)s:tn=1,'
        'dynaudnorm=f=250:g=15:p=0.90:m=%(leveler_max_gain_db)s:r=0.18:c=1,'
        'agate=threshold=%(gate_threshold)s:ratio=%(gate_ratio)s:'
        'range=%(gate_range)s:attack=%(gate_attack_ms)s:'
        'release=%(gate_release_ms)s:knee=2:detection=rms,'
        'volume=%(output_gain_db)sdB,'
        'loudnorm=I=%(target_lufs)s:LRA=11:TP=%(true_peak_db)s'
    ) % audio_cfg
    return graph + ';[acat]%s%s[a]' % (downmix, finishing)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('id')
    ap.add_argument('--output')
    ap.add_argument('--candidate', action='store_true',
                    help='render roughcut-candidate.mp4 without replacing the accepted review')
    ap.add_argument('--height', type=int, default=1080)
    ap.add_argument('--crf', type=int, default=20)
    args = ap.parse_args()

    cfg = common.load_config()
    doc = common.read_json(os.path.join(common.work_dir(cfg, args.id), 'cuts.json'))
    cfg_cut = doc.get('config', cfg['cut'])
    segments = common.segments_from_cuts(doc, cfg_cut['min_segment'])
    if not segments:
        raise SystemExit('Every segment was cut away.')

    default_name = 'roughcut-candidate.mp4' if args.candidate else 'roughcut.mp4'
    output = args.output or os.path.join(
        common.episode_dir(cfg, args.id, create=True), default_name)
    output = os.path.abspath(output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    expr = selection(segments)
    graph = ("[0:v:0]select='%s',setpts=N/FRAME_RATE/TB,scale=-2:%d[v];%s"
             % (expr, args.height, audio_graph(segments, cfg.get('audio', {}))))
    cmd = [
        'ffmpeg', '-y', '-v', 'warning', '-stats', '-i', doc['source'],
        '-filter_complex', graph, '-map', '[v]', '-map', '[a]',
        '-c:v', 'libx264', '-preset', 'fast', '-crf', str(args.crf),
        '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k',
        '-ar', '48000', '-ac', '1' if cfg.get('audio', {}).get('mono', True) else '2',
        '-movflags', '+faststart', output,
    ]
    print('%d segments -> %s' % (len(segments), os.path.relpath(output, cfg['repo'])), flush=True)
    subprocess.check_call(cmd)


if __name__ == '__main__':
    sys.exit(main())

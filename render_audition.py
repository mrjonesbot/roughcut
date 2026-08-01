#!/usr/bin/env python3
"""Build fast pre-render audio QA: full 1.5x proxy and every splice junction."""

import argparse
import os
import subprocess
import sys

import common
import render_preview


def splice_graph(segments, seconds, audio_cfg):
    chains, labels = [], []
    for i, (left, right) in enumerate(zip(segments, segments[1:])):
        la, lb = max(left[0], left[1] - seconds), left[1]
        ra, rb = right[0], min(right[1], right[0] + seconds)
        chains.append('[0:a:0]atrim=start=%.6f:end=%.6f,asetpts=PTS-STARTPTS[l%d]'
                      % (la, lb, i))
        chains.append('sine=frequency=1000:duration=0.12:sample_rate=48000,'
                      'volume=0.16[t%d]' % i)
        chains.append('[0:a:0]atrim=start=%.6f:end=%.6f,asetpts=PTS-STARTPTS[r%d]'
                      % (ra, rb, i))
        chains.append('anullsrc=r=48000:cl=mono:d=0.25[s%d]' % i)
        labels.extend(['[l%d]' % i, '[t%d]' % i, '[r%d]' % i, '[s%d]' % i])
    downmix = 'aformat=channel_layouts=mono' if audio_cfg.get('mono', True) else 'anull'
    return ';'.join(chains) + ';' + ''.join(labels) + \
        'concat=n=%d:v=0:a=1,%s[a]' % (len(labels), downmix)


def run(cmd):
    print('$ ffmpeg -> ' + cmd[-1], flush=True)
    subprocess.check_call(cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('id')
    ap.add_argument('--junction-seconds', type=float, default=2.0)
    ap.add_argument('--speed', type=float, default=1.5)
    args = ap.parse_args()

    cfg = common.load_config()
    work = common.work_dir(cfg, args.id)
    doc = common.read_json(os.path.join(work, 'cuts.json'))
    segments = common.segments_from_cuts(doc, doc['config']['min_segment'])
    if len(segments) < 2:
        raise SystemExit('Need at least two kept segments for a splice audition.')
    audio_cfg = cfg.get('audio', {})
    full = os.path.join(work, 'roughcut-audio-1.5x.m4a')
    reel = os.path.join(work, 'roughcut-splice-audition.m4a')

    full_graph = render_preview.audio_graph(segments, audio_cfg) + \
        ';[a]atempo=%.6f[fast]' % args.speed
    run(['ffmpeg', '-y', '-v', 'warning', '-i', doc['source'], '-filter_complex',
         full_graph, '-map', '[fast]', '-c:a', 'aac', '-b:a', '128k', '-ar', '48000',
         '-ac', '1' if audio_cfg.get('mono', True) else '2', full])
    run(['ffmpeg', '-y', '-v', 'warning', '-i', doc['source'], '-filter_complex',
         splice_graph(segments, args.junction_seconds, audio_cfg), '-map', '[a]',
         '-c:a', 'aac', '-b:a', '128k', '-ar', '48000',
         '-ac', '1' if audio_cfg.get('mono', True) else '2', reel])
    print('%d splices -> %s' % (len(segments) - 1, os.path.relpath(reel, cfg['repo'])))
    print('full %.2fx -> %s' % (args.speed, os.path.relpath(full, cfg['repo'])))


if __name__ == '__main__':
    sys.exit(main())

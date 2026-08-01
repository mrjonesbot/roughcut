#!/usr/bin/env python3
"""Discover raw footage and build review candidates without video-dir inputs.

    /usr/bin/python3 roughcut/run_pipeline.py
    /usr/bin/python3 roughcut/run_pipeline.py 04 05 06a

With no episode arguments every unambiguous nb-yt-*-v*.MOV under ../raw is selected.
The corresponding video-* directory is an output created on demand, never an input.
"""

import argparse
import os
import subprocess
import sys

import common


def run(cmd, allow_qa_block=False):
    print('\n$ ' + ' '.join(cmd), flush=True)
    result = subprocess.run(cmd)
    if result.returncode and not (allow_qa_block and result.returncode == 2):
        raise SystemExit(result.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('episodes', nargs='*',
                    help='optional raw episode ids, e.g. 04 05 06a; default: all')
    ap.add_argument('--force-transcribe', action='store_true')
    ap.add_argument('--force-analyze', action='store_true')
    args = ap.parse_args()

    cfg = common.load_config()
    discovered = common.discover_sources(cfg)
    wanted = args.episodes or sorted(discovered)
    if not wanted:
        raise SystemExit('No nb-yt-*-v* footage found under %s'
                         % os.path.join(cfg['repo'], cfg['source_dir']))

    jobs = []
    for episode in wanted:
        hits = discovered.get(episode, [])
        if not hits:
            raise SystemExit('No raw footage discovered for episode %s' % episode)
        if len(hits) != 1:
            listing = '\n'.join('  ' + os.path.relpath(p, cfg['repo']) for p in hits)
            raise SystemExit('Episode %s has multiple raw files; combine or select one:\n%s'
                             % (episode, listing))
        jobs.append(('video-' + episode, hits[0]))

    py = '/usr/bin/python3'
    here = os.path.dirname(os.path.abspath(__file__))
    for vid, source in jobs:
        print('\n=== %s <- %s ===' % (vid, os.path.relpath(source, cfg['repo'])), flush=True)
        transcribe_cmd = [py, os.path.join(here, 'transcribe.py'), vid, '--source', source]
        if args.force_transcribe:
            transcribe_cmd.append('--force')
        run(transcribe_cmd)

        cuts_path = os.path.join(common.work_dir(cfg, vid), 'cuts.json')
        analyze_cmd = [py, os.path.join(here, 'analyze.py'), vid]
        if args.force_analyze or os.path.exists(cuts_path):
            analyze_cmd.append('--force')
        run(analyze_cmd)
        run([py, os.path.join(here, 'build_evidence.py'), vid])
        run([py, os.path.join(here, 'render_audition.py'), vid])
        run([py, os.path.join(here, 'render_preview.py'), vid, '--candidate'])
        # This first pass intentionally blocks on visual approval while caching the
        # expensive whole-output transcript and producing the contact sheet.
        run([py, os.path.join(here, 'qa_candidate.py'), vid], allow_qa_block=True)

    print('\nCandidates rendered. Inspect each contact sheet, resolve transcript warnings, '
          'then rerun qa_candidate.py with explicit approvals before promotion.')


if __name__ == '__main__':
    sys.exit(main())

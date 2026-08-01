#!/usr/bin/env python3
"""Stage 3 — cuts.json to an editable DaVinci Resolve timeline.

    /usr/bin/python3 roughcut/build_timeline.py video-06b [--replace] [--name scratch]
    /usr/bin/python3 roughcut/build_timeline.py video-06b --dry-run

Must run under /usr/bin/python3 — that is the interpreter that binds fusionscript.so.
Resolve has to be open with the project loaded.

Nothing here renders. Rebuilding after an edit to cuts.json takes about a second, which
is what makes the revision loop worth using: change a cut, rebuild, scrub.

Existing timelines are never touched. A timeline of the target name is only removed
under --replace.
"""

import argparse
import os
import sys

import common

RESOLVE_MODULES = ('/Library/Application Support/Blackmagic Design/DaVinci Resolve/'
                   'Developer/Scripting/Modules')


def connect(cfg):
    sys.path.append(RESOLVE_MODULES)
    try:
        import DaVinciResolveScript as dvr
    except ImportError:
        raise SystemExit('Resolve scripting modules not found at\n  %s' % RESOLVE_MODULES)

    resolve = dvr.scriptapp('Resolve')
    if resolve is None:
        raise SystemExit('Could not reach Resolve — is it running?')

    pm = resolve.GetProjectManager()
    project = pm.GetCurrentProject()
    want = cfg['resolve']['project']
    if project is None or project.GetName() != want:
        project = pm.LoadProject(want) or project
    if project is None:
        raise SystemExit('No project open, and could not load "%s".' % want)
    if project.GetName() != want:
        raise SystemExit('Project "%s" is open but config expects "%s". Switch or edit config.json.'
                         % (project.GetName(), want))
    return resolve, project


def find_folder(root, name):
    if root.GetName() == name:
        return root
    for sub in root.GetSubFolderList():
        hit = find_folder(sub, name)
        if hit:
            return hit
    return None


def find_clip(folder, path):
    for clip in folder.GetClipList():
        if clip.GetClipProperty('File Path') == path:
            return clip
    for sub in folder.GetSubFolderList():
        hit = find_clip(sub, path)
        if hit:
            return hit
    return None


def ensure_clip(media_pool, root, source, bin_name):
    clip = find_clip(root, source)
    if clip:
        return clip, False
    target = find_folder(root, bin_name) or root
    media_pool.SetCurrentFolder(target)
    imported = media_pool.ImportMedia([source])
    if not imported:
        raise SystemExit('Resolve refused to import %s' % source)
    return imported[0], True


def plan_segments(doc, cfg_cut, end_inclusive=False):
    """Seconds to the clip's own frame space.

    endFrame in a clipInfo is **exclusive** — measured on Resolve 20.3.2, a clipInfo of
    startFrame 548 / endFrame 672 yields a timeline item with srcIn 548 and duration
    124, not 125. Docs and folklore both say inclusive, so --end-inclusive flips it if
    a future version disagrees. Getting this backwards costs a frame per segment and
    stays invisible until the durations are added up, which is why build() checks.
    """
    fps = doc['fps_rational'][0] / float(doc['fps_rational'][1])
    total = doc['frames']
    segments = common.segments_from_cuts(doc, cfg_cut['min_segment'])

    planned = []
    for a, b in segments:
        start = max(0, int(round(a * fps)))
        if end_inclusive:
            end = min(total - 1, int(round(b * fps)) - 1)
            frames = end - start + 1
        else:
            end = min(total, int(round(b * fps)))
            frames = end - start
        if frames < 1:
            continue
        planned.append({'start': start, 'end': end, 'frames': frames, 'src': (a, b)})
    return planned, fps


def marker_plan(doc, planned, fps):
    """One marker per splice, at the timeline frame where the join lands."""
    markers, cursor = [], 0
    for cur, nxt in zip(planned, planned[1:]):
        cursor += cur['frames']
        gap_a, gap_b = cur['src'][1], nxt['src'][0]

        hit = [c for c in common.active_cuts(doc)
               if common.cut_region(c)[1] > gap_a - 1e-3
               and common.cut_region(c)[0] < gap_b + 1e-3]
        if not hit:
            continue

        reasons = []
        for c in hit:
            if c['reason'] not in reasons:
                reasons.append(c['reason'])
        note = []
        for c in hit:
            a, b = common.cut_region(c)
            body = c.get('text') or c.get('note') or ''
            note.append('%s %s (%.2fs) %s' % (c['id'], c['reason'], b - a, body))

        markers.append({
            'frame': cursor,
            'color': common.REASON_COLORS.get(reasons[0], 'Purple'),
            'name': '/'.join(reasons),
            'note': '\n'.join(note) + '\n— removed %.2fs at %s' % (gap_b - gap_a, common.fmt(gap_a)),
            'data': ','.join(c['id'] for c in hit),
        })
    return markers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('id')
    ap.add_argument('--replace', action='store_true',
                    help='delete an existing timeline of the same name first')
    ap.add_argument('--name', help='override the timeline name (use for scratch tests)')
    ap.add_argument('--dry-run', action='store_true', help='print the frame plan, touch nothing')
    ap.add_argument('--end-inclusive', action='store_true',
                    help='treat clipInfo endFrame as inclusive (see plan_segments)')
    ap.add_argument('--no-markers', action='store_true')
    args = ap.parse_args()

    cfg = common.load_config()
    cuts_path = os.path.join(common.work_dir(cfg, args.id), 'cuts.json')
    if not os.path.exists(cuts_path):
        raise SystemExit('Run analyze.py %s first.' % args.id)
    doc = common.read_json(cuts_path)

    words_path = os.path.join(common.work_dir(cfg, args.id), 'words.json')
    if os.path.exists(words_path):
        audit = common.editorial_audit(doc, common.read_json(words_path),
                                      doc.get('config', cfg['cut']), cfg)
        if audit:
            print('editorial audit:')
            for item in audit:
                print('  %s %s' % ('!' if item['level'] == 'error' else '·', item['message']))

    cfg_cut = doc.get('config', cfg['cut'])
    planned, fps = plan_segments(doc, cfg_cut, end_inclusive=args.end_inclusive)
    if not planned:
        raise SystemExit('Every segment was cut away — check cuts.json.')

    frames = sum(p['frames'] for p in planned)
    name = args.name or cfg['resolve']['timeline_name'].format(episode=common.episode_of(args.id))

    print('%s → %s' % (args.id, name))
    print('  %d segments, %d frames (%s) from %d frames (%s), −%.0f%%'
          % (len(planned), frames, common.fmt_long(frames / fps), doc['frames'],
             common.fmt_long(doc['duration']), 100.0 * (1 - frames / float(doc['frames']))))

    if args.dry_run:
        for n, p in enumerate(planned[:20], 1):
            print('  %02d  f%-7d f%-7d  %s → %s'
                  % (n, p['start'], p['end'], common.fmt(p['src'][0]), common.fmt(p['src'][1])))
        if len(planned) > 20:
            print('  … %d more' % (len(planned) - 20))
        return

    resolve, project = connect(cfg)
    media_pool = project.GetMediaPool()
    root = media_pool.GetRootFolder()

    clip, imported = ensure_clip(media_pool, root, doc['source'], cfg['resolve']['media_bin'])
    if imported:
        print('  imported %s into bin "%s"'
              % (os.path.basename(doc['source']), cfg['resolve']['media_bin']))

    existing = None
    for i in range(1, project.GetTimelineCount() + 1):
        tl = project.GetTimelineByIndex(i)
        if tl.GetName() == name:
            existing = tl
            break
    if existing:
        if not args.replace:
            raise SystemExit('Timeline "%s" already exists. Pass --replace to rebuild it.' % name)
        if not media_pool.DeleteTimelines([existing]):
            raise SystemExit('Could not delete the existing "%s".' % name)
        print('  replaced existing timeline')

    bin_folder = find_folder(root, cfg['resolve']['timeline_bin'])
    if bin_folder:
        media_pool.SetCurrentFolder(bin_folder)

    # CreateTimelineFromClips silently keeps only the first clipInfo when they all
    # reference the same media pool item — it built a 124-frame timeline out of 76
    # segments. AppendToTimeline against an empty timeline is the path that actually
    # appends. No recordFrame: clips land end to end, which sidesteps the timeline's
    # 01:00:00:00 start offset. No mediaType: video and audio stay linked.
    timeline = media_pool.CreateEmptyTimeline(name)
    if timeline is None:
        raise SystemExit('Resolve would not create timeline "%s".' % name)
    project.SetCurrentTimeline(timeline)

    clip_infos = [{'mediaPoolItem': clip, 'startFrame': p['start'], 'endFrame': p['end']}
                  for p in planned]
    appended = media_pool.AppendToTimeline(clip_infos)
    if not appended or len(appended) != len(planned):
        raise SystemExit('Appended %s of %d segments — check the frame ranges.'
                         % (len(appended) if appended else 0, len(planned)))

    actual = timeline.GetEndFrame() - timeline.GetStartFrame()
    if actual != frames:
        print('  ! frame mismatch: expected %d, timeline is %d (delta %+d, %+.2f per segment)'
              % (frames, actual, actual - frames, (actual - frames) / float(len(planned))))
    else:
        print('  frame check ok: %d' % actual)

    if not args.no_markers:
        markers = marker_plan(doc, planned, fps)
        placed = sum(1 for m in markers
                     if timeline.AddMarker(m['frame'], m['color'], m['name'], m['note'], 1, m['data']))
        print('  %d/%d splice markers placed' % (placed, len(markers)))

    project.SetCurrentTimeline(timeline)
    print('  done — "%s" is open in Resolve' % name)


if __name__ == '__main__':
    sys.exit(main())

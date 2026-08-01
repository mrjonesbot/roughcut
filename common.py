"""Shared plumbing for the rough-cut pipeline.

Written against /usr/bin/python3 (3.9) with stdlib only — that is the interpreter that
binds Resolve's fusionscript.so, so every stage stays runnable by the same one.

The one invariant worth knowing: cuts.json stores *removed* regions only. Kept segments
are always the complement of those regions over [0, duration], derived on demand by
segments_from_cuts(). Nothing caches a segment list, so a hand-edited cut can never
desync from the timeline it produces.
"""

import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, 'config.json')

# Marker colour per cut reason, so a scrub through the timeline reads at a glance.
REASON_COLORS = {
    'head': 'Blue',
    'tail': 'Blue',
    'silence': 'Blue',
    'filler': 'Yellow',
    'reset': 'Red',
    'retake': 'Red',
    'false_start': 'Red',
    'alignment_reset': 'Red',
    'near_retake': 'Red',
    'consensus_reset': 'Red',
    'cross_transcript_retry': 'Red',
    'performance_gap': 'Red',
    'short_island': 'Red',
    'script_retake': 'Red',
    'semantic_retake': 'Red',
    'retake_bridge': 'Red',
    'manual': 'Purple',
}


def load_config():
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)
    # The project is always the directory containing roughcut/.  Keeping this
    # derived makes the tool relocatable and prevents a stale absolute path from
    # sending inputs or renders to another checkout.
    cfg['repo'] = os.path.dirname(HERE)
    return cfg


def discover_sources(cfg):
    """Raw footage keyed by episode id, derived solely from raw filenames.

    Directories named video-* are outputs, never discovery inputs. Multiple files
    for one episode remain visible so the caller can reject ambiguity explicitly.
    """
    root = os.path.join(cfg['repo'], cfg['source_dir'])
    found = {}
    for path in sorted(glob.glob(os.path.join(root, '*'))):
        if os.path.splitext(path)[1].lower() not in ('.mov', '.mp4', '.mxf'):
            continue
        match = re.match(r'^nb-yt-(.+?)-v\d+(?:-|\.|$)', os.path.basename(path), re.I)
        if match:
            found.setdefault(match.group(1), []).append(os.path.abspath(path))
    return found


# --- paths -------------------------------------------------------------------


def episode_dir(cfg, vid, create=False):
    """Directory containing only reviewable episode video outputs."""
    d = os.path.join(cfg['repo'], cfg.get('output_dir', 'episodes'), vid)
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def work_dir(cfg, vid, create=False):
    # Episode state belongs beside the episode output, never inside the tool's
    # source directory. roughcut/ contains code only; the episode directory is
    # created on demand under output_dir so the repo root does not grow one
    # directory per episode forever. This is the ONLY place an episode path is
    # built — every reader and writer must route through it, or a rename here
    # silently strands artifacts at the old location.
    d = os.path.join(episode_dir(cfg, vid, create=create),
                     cfg.get('state_dir', 'roughcut-data'))
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def episode_of(vid):
    """video-06b -> 06b. Also tolerates a bare episode id."""
    m = re.match(r'^(?:video|week)-(.+)$', vid)
    return m.group(1) if m else vid


def resolve_source(cfg, vid, explicit=None):
    """Locate the raw take for an id. Ambiguity is an error, not a guess."""
    if explicit:
        p = os.path.abspath(os.path.expanduser(explicit))
        if not os.path.exists(p):
            raise SystemExit('No such file: %s' % p)
        return p

    ep = episode_of(vid)
    root = os.path.join(cfg['repo'], cfg['source_dir'])
    hits = sorted(
        glob.glob(os.path.join(root, 'nb-yt-%s.*' % ep))
        + glob.glob(os.path.join(root, 'nb-yt-%s-*' % ep))
    )
    hits = [h for h in hits if os.path.splitext(h)[1].lower() in ('.mov', '.mp4', '.mxf')]

    if not hits:
        raise SystemExit('No footage for %s under %s' % (vid, root))
    if len(hits) > 1:
        listing = '\n'.join('  ' + os.path.relpath(h, cfg['repo']) for h in hits)
        raise SystemExit(
            'Several takes match %s — pass --source to pick one:\n%s' % (vid, listing)
        )
    return hits[0]


def matching_sources(cfg, vid):
    """All raw media files whose name matches an episode id."""
    ep = episode_of(vid)
    root = os.path.join(cfg['repo'], cfg['source_dir'])
    hits = sorted(set(
        glob.glob(os.path.join(root, 'nb-yt-%s.*' % ep))
        + glob.glob(os.path.join(root, 'nb-yt-%s-*' % ep))
    ))
    return [h for h in hits if os.path.splitext(h)[1].lower() in ('.mov', '.mp4', '.mxf')]


def find_scripts(cfg, vid):
    """The episode's written script, if it exists.

    Context for the judgment pass only — what the video was *meant* to say. Cuts are
    decided from the transcript, because the take diverges from the script often
    enough that treating the script as authoritative would cut real content. But
    knowing the intent is what lets a reviewer tell a flub from a deliberate rewrite,
    and pick the take that matches the point the section was there to make.

    Teleprompter files drop the leading zero (06b -> W6b); planning docs keep it.
    """
    ep = episode_of(vid)
    m = re.match(r'^0*(\d+)([a-z]*)$', ep)
    short = '%s%s' % (m.group(1), m.group(2)) if m else ep

    def first(directory, patterns):
        for pat in patterns:
            # scripts/ is a sibling repository/root. Search below it so its own
            # internal organization (currently scripts/teleprompter) is not part of
            # roughcut's public path contract.
            hits = sorted(glob.glob(os.path.join(cfg['repo'], directory, '**', pat),
                                    recursive=True))
            hits = [p for p in hits if '_archive' not in os.path.normpath(p).split(os.sep)]
            if hits:
                return hits[0]
        return None

    return {
        'teleprompter': first(cfg['teleprompter_dir'],
                              ['W%s - *.txt' % short, 'W%s - *.txt' % ep]),
        'planning': first(cfg['script_dir'],
                          ['week-%s-*.md' % ep, 'week-%s-*.md' % short]),
    }


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
        f.write('\n')


# --- probing -----------------------------------------------------------------


def ffprobe(source):
    """Frame rate as an exact rational, plus duration and frame count."""
    import subprocess

    out = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=r_frame_rate,nb_frames,duration',
        '-of', 'json', source,
    ]).decode()
    st = json.loads(out)['streams'][0]
    num, den = st['r_frame_rate'].split('/')
    return {
        'fps': float(num) / float(den),
        'fps_rational': [int(num), int(den)],
        'duration': float(st['duration']),
        'frames': int(st['nb_frames']),
    }


# --- cut regions -------------------------------------------------------------


def cut_region(cut):
    """The span a cut removes, honouring a keep_earlier override on a retake."""
    if cut.get('keep_earlier') and cut.get('take_b'):
        return float(cut['take_b'][0]), float(cut['take_b'][1])
    return float(cut['start']), float(cut['end'])


def active_cuts(doc):
    return [c for c in doc['cuts'] if c.get('enabled', True)]


def merge_regions(regions):
    """Union of [start, end) spans, sorted. Overlapping cuts are normal — a filler
    trim and the silence beside it describe the same splice from two angles."""
    out = []
    for start, end in sorted(regions):
        if end <= start:
            continue
        if out and start <= out[-1][1] + 1e-6:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return [(a, b) for a, b in out]


def segments_from_cuts(doc, min_segment=0.0):
    """Kept spans = complement of the active cuts over [0, duration]."""
    duration = float(doc['duration'])
    removed = merge_regions([cut_region(c) for c in active_cuts(doc)])

    segments = []
    cursor = 0.0
    for start, end in removed:
        start = max(0.0, min(start, duration))
        end = max(0.0, min(end, duration))
        if start > cursor:
            segments.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < duration:
        segments.append((cursor, duration))

    return [s for s in segments if s[1] - s[0] >= min_segment]


def cuts_at_splice(doc, t, tol=1e-3):
    """Which cuts collapse to the splice landing at source time t."""
    return [c for c in active_cuts(doc) if abs(cut_region(c)[0] - t) < tol
            or cut_region(c)[0] <= t <= cut_region(c)[1]]


# --- formatting --------------------------------------------------------------


def fmt(t):
    """0:00.0 — the form that pastes straight into a Resolve search."""
    t = max(0.0, float(t))
    return '%d:%04.1f' % (int(t // 60), t % 60)


def fmt_long(t):
    t = max(0.0, float(t))
    return '%d:%02d' % (int(t // 60), int(round(t % 60)))


def normalize(word):
    """Lowercase, strip punctuation — the form all matching happens in."""
    return re.sub(r"[^a-z0-9']", '', word.lower())


# --- editorial quality -------------------------------------------------------


def editorial_audit(doc, words_doc, cfg_cut, cfg=None):
    """Warnings that make a mechanically valid timeline safer to hand to an editor."""
    words = words_doc.get('words', [])
    segments = segments_from_cuts(doc, cfg_cut.get('min_segment', 0.0))
    warnings = []

    def add(level, code, message):
        warnings.append({'level': level, 'code': code, 'message': message})

    if cfg:
        matches = matching_sources(cfg, doc['id'])
        others = [p for p in matches if os.path.abspath(p) != os.path.abspath(doc['source'])]
        if others:
            names = ', '.join(os.path.relpath(p, cfg['repo']) for p in others)
            add('warning', 'additional_sources',
                'Additional matching footage is not in this timeline: %s.' % names)

    if words:
        last_text = words[-1]['w'].strip()
        if not last_text.endswith(('.', '?', '!')):
            add('error', 'incomplete_ending',
                'Transcript ends mid-thought on “%s”; confirm another take/file is required.'
                % ' '.join(w['w'].strip() for w in words[-6:]))
        if words[-1]['end'] >= float(doc['duration']) - 0.15:
            add('warning', 'speech_at_media_end',
                'Speech reaches the end of the media, so the recording may be truncated.')

        kept_words = []
        for w in words:
            if any(w['start'] >= a - 1e-6 and w['end'] <= b + 1e-6 for a, b in segments):
                kept_words.append(w)
        stretched = [w for w in kept_words if w['end'] - w['start'] >= 1.5]
        if stretched:
            sample = ', '.join('%s “%s” (%.1fs)' %
                               (fmt(w['start']), w['w'], w['end'] - w['start'])
                               for w in stretched[:6])
            add('warning', 'alignment_anomalies',
                '%d kept words have implausibly long alignment spans; inspect for '
                'collapsed flubs/restarts: %s%s.' %
                (len(stretched), sample, '…' if len(stretched) > 6 else ''))

    short_limit = cfg_cut.get('audit_short_segment', 1.0)
    short = [(a, b) for a, b in segments if b - a < short_limit]
    if short:
        sample = ', '.join('%s (%.1fs)' % (fmt(a), b - a) for a, b in short[:6])
        add('warning', 'short_segments', '%d kept segments are under %.1fs: %s%s.'
            % (len(short), short_limit, sample, '…' if len(short) > 6 else ''))

    fragments = []
    for a, b in segments:
        ws = [w for w in words if w['start'] >= a - 1e-6 and w['end'] <= b + 1e-6]
        # A short complete sentence ("That's wrong." / "Six sections.") is often
        # deliberate emphasis, not an edit fragment.
        if (0 < len(ws) <= 2
                and not ws[-1]['w'].rstrip().endswith(('.', '?', '!'))):
            fragments.append((a, ' '.join(w['w'].strip() for w in ws)))
    if fragments:
        sample = ', '.join('%s “%s”' % (fmt(a), text) for a, text in fragments[:6])
        add('warning', 'word_fragments', '%d isolated one/two-word segments: %s%s.'
            % (len(fragments), sample, '…' if len(fragments) > 6 else ''))

    splice_times, cursor = [], 0.0
    for a, b in segments[:-1]:
        cursor += b - a
        splice_times.append(cursor)
    close_limit = cfg_cut.get('audit_close_splices', 2.0)
    close = [b for a, b in zip(splice_times, splice_times[1:]) if b - a < close_limit]
    if close:
        add('warning', 'close_splices', '%d splices land less than %.1fs apart.'
            % (len(close), close_limit))

    kept = sum(b - a for a, b in segments)
    rate = len(splice_times) / (kept / 60.0) if kept else 0.0
    rate_limit = cfg_cut.get('audit_splices_per_minute', 10.0)
    if rate > rate_limit:
        add('warning', 'splice_density',
            'Splice density is %.1f/min (review threshold %.1f/min).' % (rate, rate_limit))
    return warnings

#!/usr/bin/env python3
"""Stage 2 — word timings to candidate cuts.

    /usr/bin/python3 roughcut/analyze.py video-06b [--aggressive-filler] [--force]
    /usr/bin/python3 roughcut/analyze.py video-06b --review-only

Writes roughcut/<id>/cuts.json (the source of truth) and review.md (what the judgment
pass reads). cuts.json is never silently overwritten — it holds hand edits — so a
re-detect needs --force. After editing cuts.json, --review-only refreshes review.md
without re-detecting, keeping the doc honest about the current state.

The detectors below are deliberately conservative. They catch what is mechanically
visible: gaps, isolated fillers, verbal resets, repeated phrasing. They cannot catch a
flubbed line retried with different words — that is the judgment pass's job, and it is
why review.md prints the full transcript rather than just a cut list.
"""

import argparse
import difflib
import os
import re
import subprocess
import sys
import textwrap

import common

SENTENCE_END = ('.', '?', '!')
STOPWORDS = set('a an and the to of in is it that this you your i we they for on so but'.split())
SEMANTIC_REASONS = frozenset({
    'retake', 'reset', 'false_start', 'filler', 'alignment_reset',
    'near_retake', 'consensus_reset', 'performance_gap', 'short_island',
    'cross_transcript_retry',
    'script_retake',
    'semantic_retake',
    'retake_bridge',
})


# --- structure ---------------------------------------------------------------


def build_runs(words, min_gap):
    """A run is speech with no internal gap >= min_gap. Cuts land between runs."""
    runs, cur = [], [words[0]]
    for prev, w in zip(words, words[1:]):
        if w['start'] - prev['end'] >= min_gap:
            runs.append(cur)
            cur = [w]
        else:
            cur.append(w)
    runs.append(cur)
    return runs


def sentence_start(words, idx, floor_idx, max_back=40):
    """Index of the first word of the sentence containing words[idx].

    Bounded by floor_idx so a cut can't swallow speech from before the flub, and by
    max_back so a stretch with no punctuation can't run away.
    """
    j = idx
    limit = max(floor_idx, idx - max_back)
    while j > limit:
        if words[j - 1]['w'].rstrip().endswith(SENTENCE_END):
            break
        j -= 1
    return j


def words_in(words, a, b):
    return [w for w in words if w['start'] >= a - 1e-6 and w['end'] <= b + 1e-6]


def text_of(ws):
    return ' '.join(w['w'].strip() for w in ws).strip()


def content_tokens(text):
    return [common.normalize(x) for x in re.findall(r"[A-Za-z0-9']+", text)
            if common.normalize(x) and common.normalize(x) not in STOPWORDS]


def speech_units(words, gap=1.0, min_content=3):
    """Sentence-like delivery units retaining timestamps for script alignment."""
    units, cur = [], []
    for word in words:
        if cur and word['start'] - cur[-1]['end'] >= gap:
            units.append(cur)
            cur = []
        cur.append(word)
        if word['w'].rstrip().endswith(SENTENCE_END):
            units.append(cur)
            cur = []
    if cur:
        units.append(cur)
    return [u for u in units if len(content_tokens(text_of(u))) >= min_content]


def detect_fragment_retries(words, c):
    """Short incomplete thought followed by a fuller delivery with shared content."""
    units = speech_units(words, c['fragment_retry_gap'], min_content=1)
    cuts = []
    for first, second in zip(units, units[1:]):
        a, b = content_tokens(text_of(first)), content_tokens(text_of(second))
        if not (1 <= len(a) <= c['fragment_retry_max_words'] and
                len(b) >= c['fragment_retry_min_keeper_words']):
            continue
        shared = len(set(a) & set(b))
        if shared < c['fragment_retry_min_common_words']:
            continue
        # Complete short sentences may intentionally introduce the next sentence.
        # A fragment has no terminal punctuation or explicitly trails off.
        raw = text_of(first).rstrip()
        if raw.endswith(('.', '!', '?')) and not raw.endswith('...'):
            continue
        cuts.append(dict(
            reason='semantic_retake', start=first[0]['start'],
            end=second[0]['start'] - c['pad_head'], confidence='high',
            enabled=c.get('structural_auto_enable', False), text=raw,
            note='incomplete fragment followed by fuller delivery sharing content'))
    return cuts


def detect_script_retakes(words, script_text, c):
    """Group reworded deliveries mapping to the same teleprompter beat."""
    if not script_text:
        return []
    beats = [x.strip() for x in re.split(r'(?<=[.!?])\s+|\n\s*\n', script_text)
             if len(content_tokens(x)) >= c['script_retake_min_content_words']]
    beat_tokens = [content_tokens(x) for x in beats]
    mapped = []
    for unit in speech_units(words, c['script_retake_unit_gap']):
        ut = content_tokens(text_of(unit))
        best = None
        for bi, bt in enumerate(beat_tokens):
            shared = len(set(ut) & set(bt))
            if shared < c['script_retake_min_common_words']:
                continue
            # Both deliveries must reopen the same beat, not merely cover two
            # different halves of a long scripted sentence that ASR split apart.
            anchor = len(set(ut[:c['script_retake_anchor_words']]) &
                         set(bt[:c['script_retake_anchor_span']]))
            if anchor < c['script_retake_min_anchor_words']:
                continue
            seq = difflib.SequenceMatcher(None, ut, bt).ratio()
            coverage = shared / float(max(1, min(len(set(ut)), len(set(bt)))))
            score = .65 * seq + .35 * coverage
            if best is None or score > best[0]:
                best = (score, bi)
        if best and best[0] >= c['script_retake_score']:
            mapped.append(dict(score=best[0], beat=best[1], unit=unit))

    by_beat = {}
    for hit in mapped:
        by_beat.setdefault(hit['beat'], []).append(hit)
    cuts = []
    for beat, hits in by_beat.items():
        hits.sort(key=lambda x: x['unit'][0]['start'])
        clusters = []
        for hit in hits:
            if not clusters or hit['unit'][0]['start'] - clusters[-1][-1]['unit'][0]['start'] > c['script_retake_window']:
                clusters.append([hit])
            else:
                clusters[-1].append(hit)
        for cluster in clusters:
            if len(cluster) < 2:
                continue
            first, keeper = cluster[0], cluster[-1]
            cuts.append(dict(
                reason='script_retake', start=first['unit'][0]['start'],
                end=keeper['unit'][0]['start'] - c['pad_head'],
                confidence='high', text=text_of(first['unit']),
                enabled=c.get('structural_auto_enable', False),
                script_beat=beat, match_score=round(first['score'], 3),
                note='multiple deliveries map to teleprompter beat; keep final complete take'))
    cuts = sorted((x for x in cuts
                   if x['end'] - x['start'] >= c['script_retake_min_cut']),
                  key=lambda x: (x['start'], x['end']))
    # Adjacent script beats commonly describe the same abandoned section. Once an
    # earlier beat has identified its restart, a later overlapping hypothesis must
    # not extend the removal into the clean keeper.
    non_overlapping = []
    for cut in cuts:
        if non_overlapping and cut['start'] < non_overlapping[-1]['end']:
            continue
        non_overlapping.append(cut)
    return non_overlapping


def script_beats(script_text, min_words=4):
    return [x.strip() for x in re.split(r'(?<=[.!?])\s+|\n\s*\n', script_text or '')
            if len(content_tokens(x)) >= min_words]


def best_script_beat(text, script_text, c):
    tokens = content_tokens(text)
    best = None
    for i, beat in enumerate(script_beats(script_text, c['script_retake_min_content_words'])):
        bt = content_tokens(beat)
        shared = len(set(tokens) & set(bt))
        if shared < c['script_guard_min_common_words']:
            continue
        seq = difflib.SequenceMatcher(None, tokens, bt).ratio()
        coverage = shared / float(max(1, min(len(set(tokens)), len(set(bt)))))
        score = .65 * seq + .35 * coverage
        if best is None or score > best[0]:
            best = (score, i)
    return best


def apply_script_intent_guards(cuts, words, script_text, c):
    """Protect intentional parallel wording assigned to different script beats."""
    if not script_text:
        return
    for cut in cuts:
        if cut['reason'] != 'retake' or not cut.get('enabled', True) or not cut.get('take_b'):
            continue
        a0, a1 = cut.get('take_a', [cut['start'], cut['end']])
        b0, b1 = cut['take_b']
        left = text_of([w for w in words if w['start'] >= a0 and w['end'] <= a1])
        right = text_of([w for w in words if w['start'] >= b0 and w['end'] <= b1])
        first = best_script_beat(left, script_text, c)
        second = best_script_beat(right, script_text, c)
        if (first and second and first[0] >= c['script_guard_score']
                and second[0] >= c['script_guard_score'] and first[1] != second[1]):
            cut['enabled'] = False
            cut['note'] = (cut.get('note') or '') + \
                ' [disabled: repetitions map to different teleprompter beats]'


def detect_semantic_retakes(words, c):
    """Nearby reworded retries sharing an opening concept and content."""
    units = speech_units(words, c['semantic_retake_unit_gap'])
    cuts = []
    for i, first in enumerate(units):
        a = content_tokens(text_of(first))
        if len(a) < c['semantic_retake_min_words']:
            continue
        best = None
        for second in units[i + 1:]:
            gap = second[0]['start'] - first[0]['start']
            if gap > c['semantic_retake_window']:
                break
            b = content_tokens(text_of(second))
            if len(b) < c['semantic_retake_min_words']:
                continue
            shared = len(set(a) & set(b))
            anchor = len(set(a[:c['semantic_retake_anchor_words']]) &
                         set(b[:c['semantic_retake_anchor_words']]))
            if shared < c['semantic_retake_min_common_words'] or anchor < 1:
                continue
            seq = difflib.SequenceMatcher(None, a, b).ratio()
            overlap = shared / float(max(1, min(len(set(a)), len(set(b)))))
            score = .55 * seq + .45 * overlap
            # In a retry cluster the last qualifying delivery is the keeper; the
            # most textually similar one may itself be another abandoned attempt.
            if score >= c['semantic_retake_score']:
                best = (score, second)
        if best:
            score, keeper = best
            cuts.append(dict(
                reason='semantic_retake', start=first[0]['start'],
                end=keeper[0]['start'] - c['pad_head'], confidence='medium',
                enabled=c.get('structural_auto_enable', False),
                text=text_of(first), match_score=round(score, 3),
                note='nearby reworded delivery shares opening concept; keep later take'))
    cuts.sort(key=lambda x: (x['start'], x['end']))
    out = []
    for cut in cuts:
        if out and cut['start'] < out[-1]['end']:
            continue
        out.append(cut)
    return out


def phrase_match(tokens, phrase_tokens, at):
    return tokens[at:at + len(phrase_tokens)] == phrase_tokens


# --- detectors ---------------------------------------------------------------


def detect_silence(words, duration, c, audio_silences=None):
    """Gaps, plus the dead air before the first word and after the last.

    Sentence-ending pauses and unmistakable section gaps are safe automatic cuts.
    Shorter sentence-internal pauses are useful performance rhythm, so they remain
    visible as disabled review candidates unless another detector identifies the
    surrounding region as a retake/reset/filler.
    """
    cuts = []
    pad_head, pad_tail = c['pad_head'], c['pad_tail']

    if c['trim_head']:
        end = words[0]['start'] - pad_head
        if end > 0.05:
            cuts.append(dict(reason='head', start=0.0, end=end, confidence='high'))

    for prev, w in zip(words, words[1:]):
        if w['start'] - prev['end'] < c['min_gap']:
            continue
        raw_gap = w['start'] - prev['end']
        sentence_boundary = prev['w'].rstrip().endswith(SENTENCE_END)
        if not sentence_boundary and raw_gap < c['sentence_internal_gap']:
            continue
        enabled = sentence_boundary or raw_gap >= c['section_gap']
        a, b = prev['end'] + pad_tail, w['start'] - pad_head
        # Word gaps are only hypotheses: ASR can omit an entire spoken retry. Limit
        # removals to silence measured in the source audio so missing transcript text
        # can never be mistaken for dead air.
        spans = [(a, b)] if audio_silences is None else [
            (max(a, sa), min(b, sb)) for sa, sb in audio_silences
            if min(b, sb) - max(a, sa) > 0.05]
        for cut_a, cut_b in spans:
            if cut_b - cut_a <= 0.05:
                continue
            cuts.append(dict(
                reason='silence', start=cut_a, end=cut_b,
                confidence='high' if enabled else 'low',
                enabled=enabled,
                note=('sentence/section boundary' if enabled else
                      'sentence-internal pause; kept for delivery rhythm'),
            ))

    if c['trim_tail']:
        start = words[-1]['end'] + pad_tail
        if duration - start > 0.05:
            cuts.append(dict(reason='tail', start=start, end=duration, confidence='high'))

    return cuts


def source_silences(source, c):
    """Return real audio silences used to validate suspicious ASR alignments."""
    filt = 'silencedetect=noise=%sdB:d=%s' % (
        c['alignment_silence_db'], c['alignment_reset_pause'])
    proc = subprocess.run(
        ['ffmpeg', '-hide_banner', '-nostats', '-i', source, '-vn',
         '-af', filt, '-f', 'null', '-'],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=True)
    starts, spans = [], []
    for line in proc.stderr.splitlines():
        hit = re.search(r'silence_(start|end):\s*([0-9.]+)', line)
        if not hit:
            continue
        if hit.group(1) == 'start':
            starts.append(float(hit.group(2)))
        elif starts:
            spans.append((starts.pop(0), float(hit.group(2))))
    return spans


def detect_alignment_resets(doc, c, silences=None):
    """Recover retakes hidden when WhisperX collapses speech into one long word.

    A genuinely aligned word cannot contain a substantial region of source silence.
    When one does, the alignment has swallowed unrepresented performance. For talking-
    head footage the safe edit is the current sentence through the final internal reset
    pause, retaining the delivery that follows it. Long continuous deliveries are left
    alone, so duration by itself never causes a cut.
    """
    words = doc['words']
    suspect = [(i, w) for i, w in enumerate(words)
               if w['end'] - w['start'] >= c['alignment_anomaly_seconds']]
    if not suspect:
        return []
    silences = silences if silences is not None else source_silences(doc['source'], c)
    cuts = []
    for i, word in suspect:
        strict_internal = [(a, b) for a, b in silences
                           if a >= word['start'] + c['alignment_min_speech_side']
                           and b <= word['end'] - c['alignment_min_speech_side']]
        # A collapsed retry can place the reset pause at the leading edge of a
        # stretched word: the first attempt ends in the prior word, then omitted
        # speech resumes inside this word's bogus duration. Accept that topology
        # only when the pause hugs both word boundaries and leaves real duration
        # after it. Cross-transcript intersection still decides whether it cuts.
        prior_end = words[i - 1]['end'] if i else word['start']
        leading_edge = [(a, b) for a, b in silences
                        if word['start'] - c['alignment_leading_slop'] <= a
                        <= word['start'] + c['alignment_leading_slop']
                        and 0 <= a - prior_end <= c['alignment_prior_word_slop']
                        and b <= word['end'] - c['alignment_min_speech_side']]
        internal = strict_internal + [x for x in leading_edge if x not in strict_internal]
        if not internal:
            continue
        # Once an internal reset proves the alignment corrupt, include a trailing
        # handling/cough pause that begins just beyond the bogus word boundary and
        # ends before the next reliably aligned word.
        next_start = words[i + 1]['start'] if i + 1 < len(words) else word['end']
        trailing = [(a, b) for a, b in silences
                    if a >= internal[-1][0]
                    and a <= word['end'] + c['alignment_trailing_slop']
                    and b <= next_start]
        _, reset_end = (trailing or internal)[-1]
        first = sentence_start(words, i, 0)
        cuts.append(dict(
            reason='alignment_reset', start=words[first]['start'],
            end=max(words[first]['start'], reset_end - c['pad_head']),
            confidence='high', text=text_of(words[first:i + 1]),
            note=('audio reset pause hidden inside %.2fs WhisperX alignment for %r'
                  % (word['end'] - word['start'], word['w'])),
        ))
    return cuts


def consensus_alignment_resets(primary, alternate, min_overlap=.25):
    """Keep only the reset interval independently supported by both alignments.

    Alignment corruption makes sentence boundaries untrustworthy. A secondary pass
    confirming that *some* anomaly exists is not permission to retain the primary
    pass's wider boundary: doing that can delete clean speech swallowed by one bogus
    word. The intersection is the only interval for which both passes provide
    independent temporal evidence. Other retake detectors may safely expand the
    abandoned attempt when their own textual evidence supports it.
    """
    confirmed = []
    for cut in primary:
        matches = []
        for other in alternate:
            start, end = max(cut['start'], other['start']), min(cut['end'], other['end'])
            if end - start > min_overlap:
                matches.append((end - start, start, end, other))
        if not matches:
            continue
        _, start, end, other = max(matches)
        bounded = dict(cut, start=start, end=end)
        bounded['note'] = ((cut.get('note') or '')
                           + ' [bounded to overlap confirmed by both transcript alignments]')
        bounded['consensus_bounds'] = {
            'primary': [round(cut['start'], 3), round(cut['end'], 3)],
            'alternate': [round(other['start'], 3), round(other['end'], 3)],
        }
        confirmed.append(bounded)
    return confirmed


def detect_near_retake(words, c):
    """Adjacent five-word retries with one changed word (everyone -> anyone)."""
    tokens = [common.normalize(w['w']) for w in words]
    cuts = []
    n = 5
    for i in range(len(words) - n):
        for j in range(i + n, min(len(words) - n + 1, i + 35)):
            if words[j]['start'] - words[i]['start'] > c['retake_near_gap']:
                break
            a, b = tokens[i:i+n], tokens[j:j+n]
            matches = sum(x == y for x, y in zip(a, b))
            if matches == n - 1 and a[0] == b[0] and a[-2:] == b[-2:]:
                first = sentence_start(words, i, 0)
                gaps = [(words[k]['start'] - words[k - 1]['end'], k)
                        for k in range(i + 1, j + 1)]
                pause, keeper = max(gaps)
                if pause < c['min_gap']:
                    keeper = sentence_start(words, j, 0)
                    if keeper <= first:
                        continue
                # The matching window may begin several words into each attempt.
                # Cutting to words[j] shears those leading keeper words; both
                # boundaries must resolve to their complete sentence attempts.
                cuts.append(dict(reason='near_retake', start=words[first]['start'],
                                 end=words[keeper]['start'] - c['pad_head'],
                                 confidence='high', text=text_of(words[i:i+n]),
                                 note='one-word-variant retry found by independent transcript'))
                break
    return cuts


def detect_consensus_gap_reset(primary, alternate, c):
    """Find a repeated sentence start concealed inside a primary transcript gap."""
    alt_tokens = [common.normalize(w['w']) for w in alternate]
    cuts = []
    for i, (prev, word) in enumerate(zip(primary, primary[1:]), 1):
        if word['start'] - prev['end'] < c['consensus_gap_seconds']:
            continue
        first = sentence_start(primary, i - 1, 0)
        prefix = [common.normalize(w['w']) for w in primary[first:first + 2]]
        if len(prefix) < 2:
            continue
        for j in range(len(alternate) - 1):
            if not (prev['end'] <= alternate[j]['start'] <= word['start']):
                continue
            if alt_tokens[j:j + 2] == prefix:
                cuts.append(dict(reason='consensus_reset',
                                 start=primary[first]['start'],
                                 end=alternate[j]['start'] - c['pad_head'],
                                 confidence='high',
                                 text=text_of(primary[first:i]),
                                 note='independent transcript recovered restart inside primary word gap'))
                break
    return cuts


def detect_cross_transcript_retries(primary, alternate, silences, script_text, c):
    """Recover retries when each ASR pass selects a different delivery.

    Whisper can turn attempt/pause/restart into one fluent transcript, with one pass
    timestamping the shared phrase on the abandoned attempt and another on the clean
    take. Require a unique shared phrase, material timestamp disagreement, verified
    source silence between the placements, and both surrounding deliveries mapping to
    the same script beat. No single signal is allowed to create this cut.
    """
    if not script_text:
        return []
    n = c['cross_transcript_ngram']
    p_tokens = [common.normalize(w['w']) for w in primary]
    a_tokens = [common.normalize(w['w']) for w in alternate]

    def grams(tokens):
        found = {}
        for i in range(len(tokens) - n + 1):
            gram = tuple(tokens[i:i + n])
            if all(gram) and not all(x in STOPWORDS for x in gram):
                found.setdefault(gram, []).append(i)
        return found

    def sentence(words, at):
        start = sentence_start(words, at, 0)
        end = at
        while end + 1 < len(words) and not words[end]['w'].rstrip().endswith(SENTENCE_END):
            end += 1
        return start, end

    candidates = {}
    p_grams, a_grams = grams(p_tokens), grams(a_tokens)
    for gram in set(p_grams) & set(a_grams):
        # Ambiguous phrases repeated within a pass belong to the normal retake
        # detector; cross-pass disagreement is safe only when each pass chose once.
        if len(p_grams[gram]) != 1 or len(a_grams[gram]) != 1:
            continue
        pi, ai = p_grams[gram][0], a_grams[gram][0]
        p_time, a_time = primary[pi]['start'], alternate[ai]['start']
        delta = abs(p_time - a_time)
        if not c['cross_transcript_min_delta'] <= delta <= c['cross_transcript_max_delta']:
            continue
        early_words, early_i, late_words, late_i = (
            (primary, pi, alternate, ai) if p_time < a_time
            else (alternate, ai, primary, pi))
        early_start_i, early_end_i = sentence(early_words, early_i)
        late_start_i, late_end_i = sentence(late_words, late_i)
        early_start = early_words[early_start_i]['start']
        late_start = late_words[late_start_i]['start']
        late_anchor = late_words[late_i]['start']
        evidence = [(a, b) for a, b in silences
                    if b - a >= c['cross_transcript_min_silence']
                    and a > early_start and b <= late_anchor]
        if not evidence or late_start - early_start < c['script_retake_min_cut']:
            continue
        left = best_script_beat(text_of(early_words[early_start_i:early_end_i + 1]),
                                script_text, c)
        right = best_script_beat(text_of(late_words[late_start_i:late_end_i + 1]),
                                 script_text, c)
        if not (left and right and left[1] == right[1]
                and left[0] >= c['cross_transcript_script_score']
                and right[0] >= c['cross_transcript_script_score']):
            continue
        end = late_start - c['pad_head']
        key = (round(early_start, 2), round(end, 2))
        candidates[key] = dict(
            reason='cross_transcript_retry', start=early_start, end=end,
            confidence='high', text=text_of(early_words[early_start_i:early_end_i + 1]),
            take_a=[early_start, end],
            take_b=[late_start, late_words[late_end_i]['end']],
            transcript_delta=round(delta, 3), script_beat=left[1],
            note=('independent transcripts place the same scripted phrase %.2fs apart; '
                  'source silence confirms an attempt/restart boundary' % delta))
    return sorted(candidates.values(), key=lambda x: (x['start'], x['end']))


def detect_performance_gaps(primary, alternate, c):
    """Remove long between-take handling gaps while preserving omitted speech."""
    slate = set(c['performance_slate_words'])
    cuts = []
    for prev, word in zip(primary, primary[1:]):
        if word['start'] - prev['end'] < c['performance_gap_seconds']:
            continue
        found = [w for w in alternate
                 if w['start'] >= prev['end'] and w['end'] <= word['start']]
        # With no alternate words this may be speech both ASR passes omitted. Audio
        # activity alone cannot distinguish a clean retry from handling noise.
        if not found:
            continue
        substantive = [w for w in found if common.normalize(w['w']) not in slate]
        if substantive:
            continue
        a = prev['end'] + c['pad_tail']
        b = word['start'] - c['pad_head']
        if b > a:
            cuts.append(dict(
                reason='performance_gap', start=a, end=b, confidence='high',
                text=text_of(found),
                note='between-take gap containing only slate word(s)'))
    return cuts


def detect_short_islands(words, cuts, c):
    """Close flash-frame islands left between overlapping detector regions."""
    regions = common.merge_regions([
        common.cut_region(cut) for cut in cuts if cut.get('enabled', True)])
    out = []
    for (_, left_end), (right_start, _) in zip(regions, regions[1:]):
        if right_start - left_end > c['auto_short_island']:
            continue
        spoken = [w for w in words
                  if w['start'] < right_start and w['end'] > left_end]
        if spoken:
            continue
        out.append(dict(
            reason='short_island', start=left_end, end=right_start,
            confidence='high',
            note='speech-free flash-frame island between active cuts'))
    return out


def detect_retake_bridges(words, cuts, c):
    """Close short spoken islands bracketed by confirmed abandoned attempts."""
    semantic = common.merge_regions([
        common.cut_region(x) for x in cuts
        if x.get('enabled', True) and x['reason'] in SEMANTIC_REASONS
        and x['reason'] not in ('retake_bridge', 'filler')])
    out = []
    for (_, left), (right, _) in zip(semantic, semantic[1:]):
        if right - left > c['retake_bridge_max_seconds']:
            continue
        spoken = [w for w in words if w['start'] >= left and w['end'] <= right]
        if len(spoken) < c['retake_bridge_min_words']:
            continue
        out.append(dict(
            reason='retake_bridge', start=left, end=right,
            confidence='low', enabled=c.get('retake_bridge_auto_enable', False),
            text=text_of(spoken),
            note='spoken island bracketed by independently detected retake regions'))
    return out


def apply_visual_guards(cuts, silences, c):
    """Tighten cut boundaries inside verified silence to avoid facial tics."""
    for cut in cuts:
        if not cut.get('enabled', True):
            continue
        changed = False
        for a, b in silences:
            if b - a < c['visual_guard_min_silence']:
                continue
            slop = c['visual_guard_boundary_slop']
            onset_slop = c.get('visual_guard_onset_slop', slop)
            if a <= cut['start'] <= b + onset_slop:
                guarded = a + c['visual_tail_hold']
                if guarded < cut['start']:
                    cut['start'] = guarded
                    changed = True
            if a - slop <= cut['end'] <= b:
                guarded = b - c['visual_head_hold']
                if guarded > cut['end']:
                    cut['end'] = guarded
                    changed = True
        if changed:
            tag = '[visual silence guard]'
            note = cut.get('note') or ''
            if tag not in note:
                cut['note'] = (note + ' ' + tag).strip()


def apply_protected_ranges(cuts, protected):
    """Prevent future detector passes from deleting editorially approved speech."""
    for cut in cuts:
        if cut['reason'] not in SEMANTIC_REASONS or not cut.get('enabled', True):
            continue
        if any(min(cut['end'], p['end']) - max(cut['start'], p['start']) > 0.05
               for p in protected):
            cut['enabled'] = False
            cut['note'] = (cut.get('note') or '') + ' [disabled by protected range]'


def detect_filler(runs, fillers, c):
    """Only fillers that sit against a gap.

    A filler in the middle of a phrase has no silence to hide the splice in — cutting
    it produces an audible jump. Leading and trailing ones merge into the gap already
    being removed beside them, which is why they're safe.
    """
    cuts = []
    for run in runs:
        flags = [common.normalize(w['w']) in fillers for w in run]
        if not any(flags):
            continue

        if all(flags):
            cuts.append(dict(reason='filler', start=run[0]['start'], end=run[-1]['end'],
                             confidence='high', text=text_of(run)))
            continue

        lead = 0
        while flags[lead]:
            lead += 1
        if lead:
            cuts.append(dict(reason='filler', start=run[0]['start'],
                             end=run[lead]['start'] - c['pad_head'],
                             confidence='high', text=text_of(run[:lead])))

        trail = 0
        while flags[len(run) - 1 - trail]:
            trail += 1
        if trail:
            cuts.append(dict(reason='filler',
                             start=run[len(run) - trail - 1]['end'] + c['pad_tail'],
                             end=run[-1]['end'], confidence='high',
                             text=text_of(run[len(run) - trail:])))
    return cuts


def detect_reset(words, runs, c):
    """Verbal resets — the highest-precision retake signal available.

    Strong phrases ("let me start that over") fire anywhere. Weak ones ("sorry") fire
    only at the head of a run, i.e. spoken into a pause after stopping — "sorry" mid
    sentence is almost always content.
    """
    cuts = []
    run_start_idx = {run[0]['i'] for run in runs}
    tokens = [common.normalize(w['w']) for w in words]

    candidates = [(p, 'strong') for p in c['reset_phrases_strong']]
    candidates += [(p, 'weak') for p in c['reset_phrases_weak']]

    for phrase, strength in candidates:
        pt = [common.normalize(t) for t in phrase.split()]
        for i in range(len(tokens) - len(pt) + 1):
            if not phrase_match(tokens, pt, i):
                continue
            # "take three" is a slate only when spoken as the start of a run.
            # In ordinary content ("your rules take three board members") it is
            # not a reset and must never delete the sentence.
            if phrase in ('take two', 'take three') and words[i]['i'] not in run_start_idx:
                continue
            if strength == 'weak' and words[i]['i'] not in run_start_idx:
                continue

            last = i + len(pt) - 1
            # Reach back past the pause into the flubbed attempt, stopping at the
            # last completed sentence.
            start_idx = sentence_start(words, i, floor_idx=0)
            back = words[i]['start'] - words[start_idx]['start']
            if back > 20.0:
                start_idx = i

            cuts.append(dict(
                reason='reset', start=words[start_idx]['start'],
                end=words[last]['end'] + c['pad_tail'],
                confidence='high' if strength == 'strong' else 'medium',
                text=text_of(words[start_idx:last + 1]),
                note='reset phrase "%s"' % phrase,
            ))
    return cuts


def detect_retake(words, runs, c):
    """A phrase said twice inside retake_window is a restart. Keep the later attempt.

    The cut runs from the first attempt's sentence start to wherever the retry begins.
    Both ends are bounded: backwards by the run holding the first attempt, so a cut
    can't swallow content the retry never restates; forwards by the largest pause
    between the two, so it can't eat the front of the keeper.
    """
    n = c['retake_ngram']
    idx_of_run = {}
    for ri, run in enumerate(runs):
        for w in run:
            idx_of_run[w['i']] = ri
    run_floor = {ri: run[0]['i'] for ri, run in enumerate(runs)}

    tokens = [common.normalize(w['w']) for w in words]
    grams = {}
    for i in range(len(tokens) - n + 1):
        if any(not t for t in tokens[i:i + n]):
            continue
        grams.setdefault(' '.join(tokens[i:i + n]), []).append(i)

    def maximal_match(p, q):
        """How far the two attempts agree, extended maximally both ways.

        This is what separates a restart from a phrase the video just leans on. A
        retake re-says a whole clause, so the shared span runs well past the matched
        n-gram. A spine phrase ("your governing documents") that recurs by design
        shares only itself and diverges immediately on both sides.
        """
        back = 0
        while p - back - 1 >= 0 and q - back - 1 > p and tokens[p - back - 1] == tokens[q - back - 1]:
            back += 1
        fwd = 0
        while q + fwd < len(tokens) and tokens[p + fwd] == tokens[q + fwd]:
            fwd += 1
        return back + fwd

    cuts = []
    for gram, positions in grams.items():
        if not 2 <= len(positions) <= c['retake_max_repeats']:
            continue
        if all(t in STOPWORDS for t in gram.split()):
            continue

        for p, q in zip(positions, positions[1:]):
            gap = words[q]['start'] - words[p]['start']
            if gap > c['retake_window']:
                continue
            # Distance-scaled evidence. Attempts seconds apart are a stumble and need
            # no more proof than the match itself; the further apart they are, the more
            # likely the repeat is deliberate, so demand a longer agreement.
            #
            # Failing that test does not drop the candidate — it ships it disabled.
            # A short match at long range means either a phrase the video leans on by
            # design or a retry that was reworded, and nothing mechanical tells those
            # apart. Dropping would silently lose real retakes; enabling would silently
            # eat real content. Disabled puts it in review.md for the judgment pass to
            # opt in, which is the only place the distinction can actually be made.
            match = maximal_match(p, q)
            weak = gap > c['retake_near_gap'] and match < c['retake_min_match_far']

            floor = run_floor[idx_of_run[words[p]['i']]]
            start_idx = sentence_start(words, p, floor_idx=floor)
            a_start = words[start_idx]['start']

            # The retry begins after the *largest* pause between the two attempts —
            # not where the n-gram recurs, and not at the nearest run boundary. A
            # retry often contains its own short pauses ("The third area to …
            # review is voting thresholds"), so the nearest boundary lands mid-retry
            # and the cut eats the front of the keeper. The longest pause is where he
            # stopped, thought, and started again. Falls back to the match itself when
            # both attempts share a run — an immediate stutter with no pause at all.
            best_gap, restart = 0.0, None
            for k in range(p + 1, q + 1):
                pause = words[k]['start'] - words[k - 1]['end']
                if pause >= c['min_gap'] and pause > best_gap:
                    best_gap, restart = pause, k
            if restart is None or words[restart]['start'] <= a_start:
                # No pause between the attempts — an immediate stutter, all inside one
                # run. The retry still starts at a sentence boundary, and ending at the
                # n-gram instead would shear the opening words off the keeper
                # ("But here's the | thing, you don't have to read them cover to cover").
                restart = sentence_start(words, q, floor_idx=start_idx + 1)
            # ASR word starts can land just after the initial consonant. Preserve
            # the configured head pad before the keeper so a retake splice cannot
            # shear its first phoneme (and so the picture has a short landing).
            a_end = max(a_start, words[restart]['start'] - c['pad_head'])
            if a_end - a_start < 0.3:
                continue

            # The mirror-length estimate of the second attempt, used only if the cut
            # is flipped to keep_earlier. review.md says so; eyeball before trusting.
            b_last = min(restart + (q - start_idx) - 1, len(words) - 1)
            note = '"%s" said twice %.1fs apart' % (gram, gap)
            if weak:
                note += ('; only %d words match at that distance — could be a phrase '
                         'the video leans on, or a reworded retry. Off by default; '
                         'enable if the transcript shows a real restart.' % match)

            cuts.append(dict(
                reason='retake', start=a_start, end=a_end,
                confidence='low' if weak else 'medium',
                text=text_of(words[start_idx:q]),
                take_a=[a_start, a_end],
                take_b=[words[restart]["start"], words[b_last]["end"]],
                keep_earlier=False,
                match_words=match,
                enabled=not weak,
                note=note,
            ))

    # Nested candidates describe the same restart; the widest one wins. Enabled sorts
    # ahead of disabled at equal starts, so a weak candidate can never shadow a
    # confident one that happens to be narrower.
    cuts.sort(key=lambda x: (x['start'], not x['enabled'], -(x['end'] - x['start'])))
    kept = []
    for cut in cuts:
        if kept and cut['end'] <= kept[-1]['end']:
            continue
        kept.append(cut)
    return kept


def detect_false_start(runs, c):
    """A short run that the next run reopens with the same words."""
    cuts = []
    pre = c['false_start_prefix']
    for a, b in zip(runs, runs[1:]):
        if len(a) > c['false_start_max_words'] or len(a) < pre:
            continue
        head_a = [common.normalize(w['w']) for w in a[:pre]]
        head_b = [common.normalize(w['w']) for w in b[:pre]]
        if head_a and head_a == head_b:
            cuts.append(dict(reason='false_start', start=a[0]['start'], end=a[-1]['end'],
                             confidence='medium', text=text_of(a),
                             note='next run restarts with "%s"' % ' '.join(head_a)))
    return cuts


def carry_overrides(old, fresh):
    """Re-apply the judgment pass's decisions to a freshly detected cut list.

    A --force re-detect happens because a threshold moved, not because the human
    calls were wrong. Manual cuts carry over wholesale. Enable/disable flips and
    keep_earlier survive if a new cut still starts within half a second of the old
    one, which is stable for everything but the boundary the threshold just moved.
    Anything that can't be matched is reported rather than dropped silently — the
    alternative is a re-detect quietly undoing an hour of review.
    """
    manual = [c for c in old.get('cuts', []) if c['reason'] == 'manual']

    # An override is any divergence from what detection itself chose — which means
    # comparing against auto_enabled, not against True. Testing "is it disabled"
    # would carry the judgment pass's disables but silently revert its enables, and
    # opting a weak retake in is the commoner of the two calls.
    overrides = [c for c in old.get('cuts', [])
                 if c['reason'] != 'manual'
                 and (c.get('enabled', True) != c.get('auto_enabled', True)
                      or c.get('keep_earlier'))]

    applied, orphaned = 0, []
    for o in overrides:
        hit = None
        for f in fresh:
            if f['reason'] == o['reason'] and abs(f['start'] - o['start']) <= 0.5:
                hit = f
                break
        if hit is None:
            orphaned.append(o)
            continue
        if o.get('enabled', True) != o.get('auto_enabled', True):
            hit['enabled'] = o.get('enabled', True)
        if o.get('keep_earlier'):
            hit['keep_earlier'] = True
        hit['note'] = (hit.get('note') or '') + ' [override carried from previous run]'
        applied += 1

    return manual + fresh, applied, orphaned


def detect(doc, cfg_cut, audio_silences=None, script_text=None):
    words, duration = doc['words'], doc['duration']
    runs = build_runs(words, cfg_cut['min_gap'])
    if audio_silences is None:
        audio_silences = source_silences(doc['source'], cfg_cut)

    fillers = set(cfg_cut['filler_words'])
    if cfg_cut.get('_aggressive'):
        fillers |= set(cfg_cut['aggressive_filler_words'])

    cuts = []
    cuts += detect_silence(words, duration, cfg_cut, audio_silences)
    alternate_words = doc.get('alternate_words') or []
    primary_alignment = detect_alignment_resets(doc, cfg_cut, audio_silences)
    if not alternate_words:
        cuts += primary_alignment
    else:
        alternate_doc = dict(doc, words=alternate_words)
        alternate_alignment = detect_alignment_resets(
            alternate_doc, cfg_cut, audio_silences)
        # Two independent VAD/alignment passes must identify the same concealed
        # reset. This restores genuine collapsed retries without allowing a single
        # bad alignment to over-cut clean speech.
        cuts += consensus_alignment_resets(primary_alignment, alternate_alignment)
        cuts += detect_cross_transcript_retries(
            words, alternate_words, audio_silences, script_text, cfg_cut)
    cuts += detect_filler(runs, fillers, cfg_cut)
    cuts += detect_reset(words, runs, cfg_cut)
    cuts += detect_retake(words, runs, cfg_cut)
    cuts += detect_false_start(runs, cfg_cut)
    cuts += detect_script_retakes(words, script_text, cfg_cut)
    cuts += detect_semantic_retakes(words, cfg_cut)
    cuts += detect_fragment_retries(words, cfg_cut)
    apply_script_intent_guards(cuts, words, script_text, cfg_cut)

    alternate = alternate_words
    if alternate:
        alt_runs = build_runs(alternate, cfg_cut['min_gap'])
        secondary = (detect_reset(alternate, alt_runs, cfg_cut)
                     + detect_retake(alternate, alt_runs, cfg_cut)
                     + detect_false_start(alt_runs, cfg_cut)
                     + detect_near_retake(alternate, cfg_cut)
                     + detect_consensus_gap_reset(words, alternate, cfg_cut)
                     + detect_performance_gaps(words, alternate, cfg_cut))
        secondary += detect_fragment_retries(alternate, cfg_cut)
        apply_script_intent_guards(secondary, alternate, script_text, cfg_cut)
        for cut in secondary:
            cut['note'] = 'independent transcript: ' + (cut.get('note') or '')
        cuts += secondary

    for consensus in doc.get('consensus_words') or []:
        consensus_runs = build_runs(consensus, cfg_cut['min_gap'])
        extra = (detect_reset(consensus, consensus_runs, cfg_cut)
                 + detect_retake(consensus, consensus_runs, cfg_cut)
                 + detect_false_start(consensus_runs, cfg_cut)
                 + detect_near_retake(consensus, cfg_cut)
                 + detect_consensus_gap_reset(words, consensus, cfg_cut)
                 + detect_fragment_retries(consensus, cfg_cut))
        apply_script_intent_guards(extra, consensus, script_text, cfg_cut)
        for cut in extra:
            cut['note'] = 'third consensus transcript: ' + (cut.get('note') or '')
        cuts += extra

    cuts += detect_retake_bridges(words, cuts, cfg_cut)
    apply_visual_guards(cuts, audio_silences, cfg_cut)
    cuts += detect_short_islands(words, cuts, cfg_cut)

    # Silence inside a semantic removal is safe even when it fell mid-sentence: the
    # retake/reset/filler decision already removes the performance on both sides.
    semantic = [x for x in cuts if x['reason'] in SEMANTIC_REASONS
                and x.get('enabled', True)]
    for silence in (x for x in cuts if x['reason'] == 'silence' and not x.get('enabled', True)):
        if any(s['start'] <= silence['start'] and s['end'] >= silence['end'] for s in semantic):
            silence['enabled'] = True
            silence['confidence'] = 'high'
            silence['note'] = 'inside an enabled semantic cut'

    cuts.sort(key=lambda c: (c['start'], c['end']))
    for n, cut in enumerate(cuts, 1):
        cut['id'] = 'c%03d' % n
        cut['start'] = round(max(0.0, cut['start']), 3)
        cut['end'] = round(min(duration, cut['end']), 3)
        cut.setdefault('text', '')
        cut.setdefault('enabled', True)
        # What detection chose, before any human touches it. carry_overrides diffs
        # against this to tell a judgment call from an untouched default.
        cut['auto_enabled'] = cut['enabled']
    return [c for c in cuts if c['end'] > c['start']]


# --- review doc --------------------------------------------------------------


def removed_flags(words, doc):
    regions = common.merge_regions([common.cut_region(c) for c in common.active_cuts(doc)])
    owner = {}
    for cut in common.active_cuts(doc):
        a, b = common.cut_region(cut)
        for w in words:
            if a - 1e-6 <= w['start'] and w['end'] <= b + 1e-6:
                owner.setdefault(w['i'], cut['id'])

    flags = {}
    for w in words:
        flags[w['i']] = any(a - 1e-6 <= w['start'] and w['end'] <= b + 1e-6
                            for a, b in regions)
    return flags, owner


def render_transcript(words, doc, cfg_cut):
    flags, owner = removed_flags(words, doc)
    runs = build_runs(words, cfg_cut['min_gap'])
    lines = []

    for ri, run in enumerate(runs):
        if ri:
            gap = run[0]['start'] - runs[ri - 1][-1]['end']
            hit = [c for c in common.active_cuts(doc)
                   if common.cut_region(c)[0] < run[0]['start']
                   and common.cut_region(c)[1] > runs[ri - 1][-1]['end']]
            tags = ' '.join('%s/%s' % (c['id'], c['reason']) for c in hit) or 'not cut'
            lines.append('    %s  ------ %.2fs gap ------  %s' % (common.fmt(runs[ri - 1][-1]['end']), gap, tags))

        # Group consecutive words by kept/removed so a partial cut inside a run is visible.
        chunks, cur, state = [], [], flags[run[0]['i']]
        for w in run:
            if flags[w['i']] != state:
                chunks.append((state, cur))
                cur, state = [], flags[w['i']]
            cur.append(w)
        chunks.append((state, cur))

        parts = []
        for removed, ws in chunks:
            body = text_of(ws)
            if removed:
                cid = owner.get(ws[0]['i'], '?')
                parts.append('~~[%s] %s~~' % (cid, body))
            else:
                # Surface sub-threshold pauses — the judgment pass needs to know
                # where a cut could hide.
                bits, prev = [], None
                for w in ws:
                    if prev is not None and w['start'] - prev['end'] >= 0.30:
                        bits.append('(%.2fs)' % (w['start'] - prev['end']))
                    bits.append(w['w'].strip())
                    prev = w
                parts.append(' '.join(bits))
        text = ' '.join(parts)

        wrapped = textwrap.wrap(text, width=94, initial_indent='', subsequent_indent=' ' * 11)
        lines.append('[%s] %s' % (common.fmt(run[0]['start']), '\n'.join(wrapped) if wrapped else ''))

    return '\n'.join(lines)


def render_script_section(cfg, vid):
    """The written script, as intent — never as a cut input.

    The take diverges from the script routinely (ad-libs, reordering, better phrasing
    found on the day), so matching against it would cut real content. It earns its
    place here because it answers the question the transcript can't: what was this
    section *for*. That is what separates a flub from a deliberate rewrite, and it is
    how you pick between two takes that are both fluent.
    """
    found = common.find_scripts(cfg, vid)
    if not found['teleprompter'] and not found['planning']:
        return ['## Script\n', '_None found for %s — judge the takes on the transcript alone._\n' % vid]

    out = ['## Script — intent, not a cut list\n']
    out.append('What the shoot was aiming for. The transcript is what actually happened and is '
               'the only thing cuts are derived from; use this to tell a flub from a rewrite, to '
               'pick between two fluent takes, and to notice a planned point that never got '
               'said.\n')
    if found['planning']:
        out.append('Planning doc (sections, graphics plan, CTAs): `%s`\n'
                   % os.path.relpath(found['planning'], cfg['repo']))
    if found['teleprompter']:
        out.append('Teleprompter — `%s`:\n'
                   % os.path.relpath(found['teleprompter'], cfg['repo']))
        with open(found['teleprompter']) as f:
            out.append('```')
            out.append(f.read().strip())
            out.append('```')
    return out


def render_review(doc, words_doc, cfg_cut, cfg=None):
    words = words_doc['words']
    duration = doc['duration']
    segments = common.segments_from_cuts(doc, cfg_cut['min_segment'])
    kept = sum(b - a for a, b in segments)
    active = common.active_cuts(doc)

    tally = {}
    for c in active:
        tally[c['reason']] = tally.get(c['reason'], 0) + 1
    tally_str = ' · '.join('%d %s' % (v, k) for k, v in sorted(tally.items(), key=lambda kv: -kv[1]))

    out = []
    out.append('# %s — rough cut review\n' % doc['id'])
    out.append('source: `%s`' % doc['source'])
    out.append('raw %s (%.1fs) → cut %s (%.1fs)  **−%.0f%%**'
               % (common.fmt_long(duration), duration, common.fmt_long(kept), kept,
                  100.0 * (1 - kept / duration) if duration else 0))
    out.append('%d segments · %d splices · %d cuts (%s)\n'
               % (len(segments), max(0, len(segments) - 1), len(active), tally_str))

    audit = common.editorial_audit(doc, words_doc, cfg_cut, cfg)
    out.append('## Editorial audit\n')
    if audit:
        for item in audit:
            out.append('- **%s:** %s' % (item['level'].upper(), item['message']))
    else:
        out.append('_No completeness or pacing warnings._')
    out.append('')

    if cfg:
        out += render_script_section(cfg, doc['id'])
        out.append('')

    out.append('## Cuts\n')
    out.append('```')
    out.append('  id    when              dur    reason       removed')
    for c in doc['cuts']:
        a, b = common.cut_region(c)
        mark = ' ' if c.get('enabled', True) else '·'
        body = c.get('text') or c.get('note') or '—'
        if len(body) > 58:
            body = body[:55] + '…'
        out.append('%s %s  %s–%s  %5.2fs  %-11s  %s'
                   % (mark, c['id'], common.fmt(a), common.fmt(b), b - a, c['reason'], body))
    out.append('```')
    out.append('\n`·` marks a disabled cut — kept for provenance, not applied.\n')

    flips = [c for c in doc['cuts'] if c['reason'] == 'retake']
    if flips:
        out.append('Retake cuts remove the **earlier** attempt. Set `"keep_earlier": true` on one to '
                   'drop the later take instead — its span (`take_b`) is estimated by mirroring the '
                   'first attempt\'s length, so check it in the transcript before relying on it.\n')

    out.append('## Transcript\n')
    out.append('`~~[cNNN] struck text~~` is removed. `(0.42s)` is a pause too short to trip '
               '`min_gap` (%.2fs) — a cut can still hide there.\n' % cfg_cut['min_gap'])
    out.append('```')
    out.append(render_transcript(words, doc, cfg_cut))
    out.append('```')

    out.append('\n## Segments\n')
    out.append('```')
    for n, (a, b) in enumerate(segments, 1):
        ws = words_in(words, a, b)
        head = text_of(ws)[:64]
        out.append('  %02d  %s → %s  %5.1fs  "%s…"' % (n, common.fmt(a), common.fmt(b), b - a, head))
    out.append('```')

    return '\n'.join(out) + '\n'


# --- main --------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('id')
    ap.add_argument('--aggressive-filler', action='store_true',
                    help='also cut so/like/basically/actually/right at run edges')
    ap.add_argument('--review-only', action='store_true',
                    help='regenerate review.md from the existing cuts.json')
    ap.add_argument('--force', action='store_true', help='overwrite an existing cuts.json')
    args = ap.parse_args()

    cfg = common.load_config()
    d = common.work_dir(cfg, args.id)
    words_path = os.path.join(d, 'words.json')
    cuts_path = os.path.join(d, 'cuts.json')
    review_path = os.path.join(d, 'review.md')

    if not os.path.exists(words_path):
        raise SystemExit('Run transcribe.py %s first.' % args.id)
    words_doc = common.read_json(words_path)

    cfg_cut = dict(cfg['cut'])
    cfg_cut['_aggressive'] = args.aggressive_filler

    if args.review_only:
        if not os.path.exists(cuts_path):
            raise SystemExit('No cuts.json yet — run without --review-only first.')
        doc = common.read_json(cuts_path)
        # Render against the config that produced these cuts, not whatever config.json
        # says now — otherwise review.md misreports the gaps the run actually used.
        cfg_cut = dict(doc.get('config', cfg_cut))
    else:
        if os.path.exists(cuts_path) and not args.force:
            raise SystemExit(
                'cuts.json already exists and may hold hand edits.\n'
                '  --force        re-detect, carrying manual cuts and overrides across\n'
                '  --review-only  just refresh review.md from it')

        audio_silences = source_silences(words_doc['source'], cfg_cut)
        found_script = common.find_scripts(cfg, args.id).get('teleprompter')
        script_text = None
        if found_script:
            with open(found_script) as f:
                script_text = f.read()
        cuts = detect(words_doc, cfg_cut, audio_silences, script_text)
        protected = []
        if os.path.exists(cuts_path):
            previous = common.read_json(cuts_path)
            protected = previous.get('protected_ranges', [])
            cuts, applied, orphaned = carry_overrides(previous, cuts)
            print('carried %d manual cut(s) and %d override(s) from the previous run'
                  % (sum(1 for c in cuts if c['reason'] == 'manual'), applied))
            for o in orphaned:
                print('  ! dropped override on %s %s at %s — no matching cut in the new run'
                      % (o['id'], o['reason'], common.fmt(o['start'])))
            cuts.sort(key=lambda c: (c['start'], c['end']))
        # Manual cuts are carried after detection, so run boundary guards once more
        # on the fully resolved manifest before applying protected keep ranges.
        apply_visual_guards(cuts, audio_silences, cfg_cut)
        apply_protected_ranges(cuts, protected)

        doc = {
            'id': words_doc['id'],
            'source': words_doc['source'],
            'duration': words_doc['duration'],
            'frames': words_doc['frames'],
            'fps': words_doc['fps'],
            'fps_rational': words_doc['fps_rational'],
            'config': {k: v for k, v in cfg_cut.items() if not k.startswith('_')},
            'protected_ranges': protected,
            'cuts': cuts,
        }
        common.write_json(cuts_path, doc)

    with open(review_path, 'w') as f:
        f.write(render_review(doc, words_doc, cfg_cut, cfg))

    segments = common.segments_from_cuts(doc, cfg_cut['min_segment'])
    kept = sum(b - a for a, b in segments)
    print('%s: %d cuts, %d segments, %s → %s (−%.0f%%)'
          % (args.id, len(common.active_cuts(doc)), len(segments),
             common.fmt_long(doc['duration']), common.fmt_long(kept),
             100.0 * (1 - kept / doc['duration'])))
    print('review: %s' % os.path.relpath(review_path, cfg['repo']))


if __name__ == '__main__':
    sys.exit(main())

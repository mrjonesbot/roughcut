# roughcut — raw take → DaVinci Resolve timeline

Automates the one manual step in the pipeline: cutting the raw take down before graphics.
Stops at an editable Resolve timeline. Graphics, captions and export stay where they are —
`remotion/` and the `produce-episode` skill.

```
raw/nb-yt-07-v1.MOV
   │  transcribe.py     WhisperX, word-level
   ├─→ episodes/video-07/roughcut-data/words.json
   │  analyze.py        silence · filler · reset · retake · false start
   ├─→ episodes/video-07/roughcut-data/cuts.json     ← source of truth
   ├─→ episodes/video-07/roughcut-data/review.md     ← judgment input
   │  build_timeline.py  Resolve API
   └─→ timeline "nb-yt-07-roughcut", marker at every splice
```

```bash
/usr/bin/python3 roughcut/run_pipeline.py 04 05 06a

# Or omit ids to discover every unambiguous raw/nb-yt-*-v* source:
/usr/bin/python3 roughcut/run_pipeline.py

/usr/bin/python3 roughcut/transcribe.py video-07 [--source raw/…] [--force]
/usr/bin/python3 roughcut/analyze.py    video-07 [--aggressive-filler] [--force|--review-only]
/usr/bin/python3 roughcut/build_evidence.py video-07
/usr/bin/python3 roughcut/evaluate_alignment.py video-03 video-04 video-05 video-06a
/usr/bin/python3 roughcut/evaluate_acoustics.py video-03 video-04 video-05 video-06a
/usr/bin/python3 roughcut/evaluate_take_scoring.py video-03 video-04 video-05 video-06a
/usr/bin/python3 roughcut/evaluate_visuals.py video-03 video-04 video-05 video-06a
/usr/bin/python3 roughcut/evaluate_residue.py video-03 video-04 video-05 video-06a
/usr/bin/python3 roughcut/render_audition.py video-07
/usr/bin/python3 roughcut/build_timeline.py video-07 [--replace] [--dry-run] [--name scratch]
/usr/bin/python3 roughcut/render_preview.py video-07 [--output episodes/video-07/roughcut.mp4]
/usr/bin/python3 roughcut/render_preview.py video-07 --candidate
/usr/bin/python3 roughcut/qa_candidate.py video-07
/usr/bin/python3 roughcut/render_pacing.py video-07
# Inspect episodes/video-07/roughcut-data/roughcut-candidate-contact.jpg, then:
/usr/bin/python3 roughcut/qa_candidate.py video-07 --reuse-transcript --visual-approved \
  --acknowledge-warnings  # only when every printed warning is a reviewed false positive
/usr/bin/python3 roughcut/promote_candidate.py video-07
```

`run_pipeline.py` discovers footage from the project root's `raw/` directory. It derives
the episode id from the filename and creates the matching `video-*` output directory when
needed. Existing `video-*` directories are never consulted to decide what footage exists.
Reviewable MP4s live directly in each episode directory. Manifests, transcripts, evidence,
caches, audition audio, contact sheets, and QA receipts live in its `roughcut-data/`
subdirectory; the tool's top-level `roughcut/` directory contains reusable code only.
Every automated run produces two review videos: `roughcut-candidate.mp4` is the conservative
95% content edit, while `roughcut-pacing-candidate.mp4` additionally shortens only strong
pacing gaps. The strong-only report lives at `roughcut-data/pacing-suggestions.json`; neither
candidate overwrites the other or the approved `roughcut.mp4`.
`roughcut-evidence.json` is the deterministic, hash-addressed evidence layer joining every
transcript pass, script beat, audio silence, protected range and detector decision. Visual
observations use the same schema when that stage is enabled.
The `residue_analysis` section fuses rejected take traversals, unmatched script alignment,
acoustic breaks, ASR confidence, and visual anomalies into a ranked review queue. It is
deliberately `shadow_only`: candidates are evidence for pre-render review and never become
cuts, while any overlap with a protected range is excluded from recommendations.
`transcript_anomalies` records seconds-per-character outliers where Whisper alignment is
likely hiding speech. The top regions are decoded by the cached wav2vec2 CTC model already
installed with WhisperX. Its rough, frame-synchronous transcript is an independent acoustic
witness that preserves repetitions Whisper may normalize away; it is evidence-only and
never creates a cut by itself.
Written scripts are discovered recursively from the sibling `scripts/` directory
(`roughcut/../scripts/`), without treating its internal folder layout as part of the API.

The accepted `roughcut.mp4` is now promotion-gated. The QA receipt is tied to hashes of
both the rendered candidate and `cuts.json`, so a later render or edit invalidates approval.
QA checks the actual output at 1920x1080, independently transcribes it, reruns retake and
false-start detection in output time, and creates a splice-focused contact sheet with frames
200ms before, at, and 200ms after every edit. Transcript
warnings require editorial judgment; visual approval is explicit because facial tics,
teleprompter glances, and unwanted-but-fluent lines cannot be inferred safely from audio text.

Driven end to end by the `rough-cut` skill, which also does the judgment pass between
`analyze` and `build`. Run it with `/rough-cut`.

## Why it's built this way

**`cuts.json` stores removed regions, never kept ones.** Segments are derived as the
complement over `[0, duration]` on every read, so a hand edit cannot leave the two
disagreeing. Every revision is one edit to that file plus a rebuild, and since nothing
renders, a rebuild costs about a second.

**Nothing overwrites work.** `analyze.py` refuses to clobber an existing `cuts.json` (it may
hold judgment-pass edits) without `--force`; `--review-only` refreshes `review.md` from it
instead. `build_timeline.py` never writes to an existing timeline and only removes its own
target under `--replace`. `transcribe.py` caches, because it is the only slow stage.

**Rejected cuts are disabled, not deleted** — `"enabled": false` keeps the record of what was
proposed and why. Detection records its own choice in `auto_enabled`, so any divergence is a
human decision and `--force` carries it forward along with every `manual` cut. A threshold
change re-detects; it does not undo an hour of review.

**Weak retakes ship disabled rather than dropped.** A repeat far apart with only a short
shared span is genuinely ambiguous — it is either a phrase the video leans on by design or a
retry that was reworded. Dropping it would silently lose real retakes; enabling it would
silently eat real content. It appears in `review.md` marked `·` for the judgment pass to opt
in, which is the only place the distinction can actually be made.

**The script is structural evidence, never sufficient cut authority.** Ad-libs and better
phrasing must survive, so script mismatch cannot create a deletion. The script may confirm
that two independently transcribed deliveries map to the same intended beat, but an
automatic cut still requires transcript repetition or disagreement plus a verified source
pause. `review.md` also embeds the teleprompter for editorial judgment.

**The detectors are deliberately conservative.** They catch what is mechanically visible.
A flubbed line retried with *different wording* shares no n-gram and carries no reset
phrase; that is semantic, so `review.md` prints the entire transcript with pauses marked and
the judgment pass adds those cuts by hand. Tuning the heuristics harder would trade a real
miss for a false-positive rate that costs more to review than it saves.

## Requirements

No new dependencies. Resolve **Studio** (scripting is Studio-only) must be running with the
`nestingbird-yt` project open. `build_timeline.py` must run under `/usr/bin/python3` — that
is the interpreter that binds `fusionscript.so`.

WhisperX is the venv wrapper at `~/.buttercut/whisperx`, CPU + int8. Word-level timestamps
are the point: cutting on segment boundaries clips word onsets, which is exactly what makes
an auto-cut sound like one.
All Whisper passes disable previous-text conditioning to reduce fluent-continuation bias.
The optional CTC witness uses TorchAudio from the same venv and its already-cached
`WAV2VEC2_ASR_BASE_960H` checkpoint.

## Tuning

`config.json`. The knobs that matter, in order:

| | default | raise it when |
|---|---|---|
| `min_gap` | 0.55s | the cut feels choppy — fewer, longer pauses survive |
| `sentence_internal_gap` | 1.25s | sentence-internal pauses should become review candidates less often |
| `section_gap` | 2.00s | only longer internal gaps should auto-cut as unmistakable dead air |
| `pad_head` | 0.12s | word onsets are clipped |
| `pad_tail` | 0.20s | trailing sibilants are clipped |
| `cross_transcript_min_delta` | 1.00s | ordinary timestamp jitter is being mistaken for separate deliveries |
| `cross_transcript_min_silence` | 0.60s | short performance pauses are being mistaken for restart boundaries |
| `cross_transcript_script_score` | 0.70 | loose script matches are producing concealed-retry candidates |
| `alignment_leading_slop` | 0.03s | leading-edge collapsed-word pauses need stricter boundary agreement |
| `spc_ratio_threshold` | 8.0× | too many normally aligned words are entering CTC review |
| `retake_ngram` | 4 | retake cuts fire on ordinary repeated phrasing |
| `retake_window` | 35s | lower it if distant repeats pair up wrongly |
| `retake_min_match_far` | 6 | raise it to push more distant retakes into the disabled tier |
| `consensus_gap_seconds` | 1.0s | raise it if independent-ASR gap resets over-trigger |
| `performance_gap_seconds` | 2.0s | raise it to preserve more between-take handling time |
| `performance_slate_words` | good/okay/ok | add only explicit on-set slate words |
| `auto_short_island` | 0.35s | lower it if intentional very short reactions exist |
| `visual_guard_min_silence` | 0.40s | raise it if guards engage inside natural micro-pauses |
| `visual_tail_hold` | 0.20s | raise it to retain more neutral pose before a splice |
| `visual_head_hold` | 0.12s | raise it to retain more pre-roll before the next word |
| `visual_guard_boundary_slop` | 0.05s | raise only for small boundary disagreement |
| `visual_guard_onset_slop` | 0.10s | rejected-take syllables leak through before a splice |

After changing any of them, `analyze.py --force` and redo the judgment pass.

`protected_ranges` in an episode's `cuts.json` is the durable keep-list for approved
source-time speech. Any overlapping semantic detector—including reset, filler, retake,
alignment, performance-gap, and short-island cuts—is disabled on re-analysis. Use it only
after confirming the passage is intentional; ordinary removals belong in `cuts`.

Silence is phrase-aware: sentence-ending and section-length gaps cut automatically;
short sentence-internal pauses ship disabled so natural delivery rhythm survives. Gaps
inside an enabled retake/reset/filler cut remain automatic. `review.md` also audits short
fragments, closely spaced splices, incomplete endings and additional matching source files.

An alignment-integrity pass also checks the source audio behind implausibly long WhisperX
word timestamps. If a long aligned "word" contains a real reset pause with speech on both
sides, the timestamp has swallowed an untranscribed retry; the pipeline cuts the current
attempt through that pause and keeps the delivery after it. This is what catches duplicated
speech, teleprompter resets and coughs that the transcript itself never exposes. Continuous
long deliveries are never cut merely for having a long timestamp.

`render_preview.py` also applies a deterministic dialogue-finishing approximation for review
files: mono downmix, high-pass filtering, FFT background reduction, wider-dynamics leveling, +2 dB output
gain and -14 LUFS / -1.5 dBTP delivery normalization. These are FFmpeg equivalents, not
Resolve's proprietary AI Voice Isolation and Dialogue Leveler; use the native effects on the
Resolve timeline for the final master when an exact match is required.

The audio config can also remove a stable electronic comb with narrow harmonic notches.
`comb_hum_hz` is the measured fundamental (800 Hz for the current mic interference), with
the number and width of harmonics controlled separately so nearby voice content is preserved.
After leveling, a gentle downward expander suppresses the exposed mic noise in the retained
head/tail padding at edits; its threshold, range, attack and release live in `audio` config.
Set `audio.mono` to `false` only for footage whose stereo separation is intentional.

Frame math is `round(t × 30000/1001)` against the clip's own frame space. `endFrame` in a
Resolve `clipInfo` is **inclusive**. `build_timeline.py` prints a frame check comparing the
built timeline against the plan — if it reports a mismatch, that assumption is wrong for
that footage and `--end-exclusive` flips it.

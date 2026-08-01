#!/usr/bin/env python3
"""Small, dependency-free regression suite for editing invariants."""

import copy
import array
import hashlib
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import analyze
import acoustic_evidence
import build_evidence
import common
import promote_candidate
import regression
import render_pacing
import residue_analysis
import script_alignment
import take_scoring
import transcript_anomalies
import visual_evidence


class RoughcutTests(unittest.TestCase):
    def test_strong_pacing_suggestions_leave_words_and_short_pauses_untouched(self):
        words = [
            {'w': 'first.', 'start': 0, 'end': 1},
            {'w': 'second.', 'start': 2.2, 'end': 3},
            {'w': 'unfinished', 'start': 3.8, 'end': 4.4},
            {'w': 'thought.', 'start': 5.8, 'end': 6.2},
        ]
        found = render_pacing.strong_suggestions(words, 1.1, .3)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0]['start'], 1.15)
        self.assertAlmostEqual(found[0]['end'], 2.05)
        kept = render_pacing.kept_segments(7, found)
        self.assertEqual(len(kept), 2)
        self.assertAlmostEqual(kept[0][1], 1.15)
        self.assertAlmostEqual(kept[1][0], 2.05)

    def test_near_retake_preserves_words_before_shifted_match_in_keeper(self):
        tokens = ['Most', 'boards', 'start', 'looking', 'for', 'some', 'kind', 'of',
                  'crisis.', 'Most', 'boards', 'start', 'looking', 'after', 'some',
                  'kind', 'of', 'crisis.']
        words = [{'i': i, 'w': token, 'start': i * .2 + (1 if i >= 9 else 0),
                  'end': i * .2 + (1 if i >= 9 else 0) + .1}
                 for i, token in enumerate(tokens)]
        cuts = analyze.detect_near_retake(words, {'retake_near_gap': 12, 'min_gap': .55,
                                                  'pad_head': .12})
        self.assertTrue(cuts)
        self.assertTrue(all(abs(x['end'] - 2.68) < 1e-6 for x in cuts))

    def test_seconds_per_character_flags_stretched_short_word(self):
        words = [
            {'w': 'normal', 'start': 0, 'end': .24},
            {'w': 'speech', 'start': .3, 'end': .54},
            {'w': 'some', 'start': 1, 'end': 2.6},
        ]
        cfg = {'spc_baseline_max_duration': .8, 'spc_min_duration': .8,
               'spc_ratio_threshold': 8}
        result = transcript_anomalies.seconds_per_character(words, cfg)
        self.assertEqual([x['word'] for x in result['anomalies']], ['some'])

    def test_consensus_alignment_reset_uses_supported_intersection(self):
        primary = [{'reason': 'alignment_reset', 'start': 10, 'end': 30,
                    'note': 'primary collapsed clean speech'}]
        alternate = [{'reason': 'alignment_reset', 'start': 24, 'end': 28,
                      'note': 'localized anomaly'}]
        cuts = analyze.consensus_alignment_resets(primary, alternate)
        self.assertEqual([(x['start'], x['end']) for x in cuts], [(24, 28)])
        self.assertEqual(cuts[0]['consensus_bounds']['primary'], [10, 30])

    def test_alignment_reset_recovers_pause_at_stretched_word_leading_edge(self):
        doc = {'source': 'unused', 'words': [
            {'i': 0, 'w': "I've", 'start': 1, 'end': 1.2},
            {'i': 1, 'w': 'added', 'start': 1.25, 'end': 1.6},
            {'i': 2, 'w': 'some', 'start': 1.7, 'end': 3.3},
            {'i': 3, 'w': 'resources.', 'start': 3.4, 'end': 3.8},
        ]}
        cfg = {'alignment_anomaly_seconds': 1.5,
               'alignment_min_speech_side': .2, 'alignment_leading_slop': .03,
               'alignment_prior_word_slop': .15,
               'alignment_trailing_slop': .1, 'pad_head': .12}
        cuts = analyze.detect_alignment_resets(doc, cfg, [(1.69, 2.5)])
        self.assertEqual(len(cuts), 1)
        self.assertAlmostEqual(cuts[0]['start'], 1)
        self.assertAlmostEqual(cuts[0]['end'], 2.38)

    def test_retake_preserves_head_pad_before_keeper(self):
        words = []
        for i, (token, start) in enumerate([
                ('alpha', 0), ('beta', .2), ('gamma', .4), ('delta.', .6),
                ('alpha', 2), ('beta', 2.2), ('gamma', 2.4), ('delta.', 2.6)]):
            words.append({'i': i, 'w': token, 'start': start, 'end': start + .1})
        cfg = {'retake_ngram': 4, 'retake_max_repeats': 3, 'retake_window': 35,
               'retake_near_gap': 12, 'retake_min_match_far': 6,
               'min_gap': .55, 'pad_head': .12}
        cuts = analyze.detect_retake(words, analyze.build_runs(words, .55), cfg)
        self.assertAlmostEqual(cuts[0]['end'], 1.88)

    def test_cross_transcript_retry_requires_time_silence_and_same_script_beat(self):
        def words(start):
            tokens = ['We', 'will', 'walk', 'you', 'through', 'the', 'numbers.']
            return [{'i': i, 'w': token, 'start': start + i * .2,
                     'end': start + i * .2 + .1, 'score': .9}
                    for i, token in enumerate(tokens)]
        cfg = {'cross_transcript_ngram': 5, 'cross_transcript_min_delta': 1,
               'cross_transcript_max_delta': 8, 'cross_transcript_min_silence': .6,
               'cross_transcript_script_score': .7, 'script_retake_min_cut': .75,
               'script_retake_min_content_words': 4,
               'script_guard_min_common_words': 3, 'pad_head': .12}
        cuts = analyze.detect_cross_transcript_retries(
            words(10), words(13), [(11.5, 12.8)],
            'We will walk you through the numbers.', cfg)
        self.assertEqual(len(cuts), 1)
        self.assertAlmostEqual(cuts[0]['end'], 12.88)
        self.assertEqual(cuts[0]['script_beat'], 0)
        self.assertEqual(analyze.detect_cross_transcript_retries(
            words(10), words(13), [], 'We will walk you through the numbers.', cfg), [])

    def test_residue_fusion_is_shadow_only_and_honors_protection(self):
        alignment = {'units': [
            {'id': 0, 'start': 1, 'end': 3, 'complete': False, 'asr_score': .6},
            {'id': 1, 'start': 4, 'end': 8, 'complete': False, 'asr_score': .6},
        ], 'residue_unit_ids': [0, 1]}
        acoustic = [{'unit_id': 0, 'performance_break_score': .8},
                    {'unit_id': 1, 'performance_break_score': .8}]
        visual = [{'unit_id': 0, 'off_camera_score': .5},
                  {'unit_id': 1, 'off_camera_score': .5}]
        cfg = {'incomplete_weight': .24, 'break_weight': .22, 'visual_weight': .1,
               'low_asr_weight': .1, 'duration_weight': .12,
               'take_rejection_bonus': .18, 'long_span_seconds': 12,
               'review_threshold': .42}
        result = residue_analysis.analyze(
            alignment, {'rejected_traversals': []}, acoustic, visual,
            [{'start': 2, 'end': 2.5}], cfg)
        self.assertEqual(result['authority'], 'shadow_only')
        self.assertTrue(result['candidates'][0]['protected_conflict'])
        self.assertFalse(result['candidates'][0]['review_recommended'])

    def test_visual_aggregation_penalizes_missing_face(self):
        units = [{'id': 0, 'start': 0, 'end': 1}]
        observations = [
            {'time': 0, 'face_present': True, 'eyes': 2, 'face_center_offset': .02,
             'frame_motion': .1, 'mouth_motion': .1},
            {'time': 1, 'face_present': False, 'eyes': 0, 'face_center_offset': None,
             'frame_motion': .2, 'mouth_motion': None},
        ]
        metric = visual_evidence.aggregate(units, observations)[0]
        self.assertEqual(metric['face_presence'], .5)
        self.assertGreater(metric['off_camera_score'], .25)

    def test_visual_transition_scores_face_position_jump(self):
        cuts = [{'id': 'c1', 'start': 1, 'end': 2, 'enabled': True}]
        observations = [
            {'time': 1, 'face_center_x': .4, 'visual_anomaly_score': .1,
             'frame_motion': .01},
            {'time': 2, 'face_center_x': .6, 'visual_anomaly_score': .1,
             'frame_motion': .01},
        ]
        score = visual_evidence.score_transitions(cuts, observations)[0]
        self.assertGreater(score['transition_risk'], .25)

    def test_take_scoring_prefers_complete_high_confidence_delivery(self):
        alignment = {
            'units': [
                {'id': 0, 'start': 0, 'end': 1, 'complete': False, 'asr_score': .7},
                {'id': 1, 'start': 3, 'end': 5, 'complete': True, 'asr_score': .95},
            ],
            'candidates': [
                {'unit': 0, 'beat': 2, 'score': .8},
                {'unit': 1, 'beat': 2, 'score': .8},
            ],
        }
        acoustic = [
            {'unit_id': 0, 'performance_break_score': .8},
            {'unit_id': 1, 'performance_break_score': .1},
        ]
        cfg = {'complete_bonus': .1, 'asr_weight': .05, 'acoustic_weight': .08,
               'recency_weight': .03, 'group_max_gap': 1.5,
               'boundary_pad': .12,
               'residue_min_span': 2, 'residue_min_incomplete_fraction': .25,
               'residue_min_break_score': .4}
        result = take_scoring.score(alignment, acoustic, cfg)
        self.assertEqual(result['keepers'][0]['unit_ids'], [1])
        self.assertEqual(result['rejected_traversals'][0]['unit_ids'], [0])

    def test_acoustic_break_score_rewards_pause_and_live_tail(self):
        rate = 100
        samples = array.array('h', [1000] * 400)
        units = [
            {'id': 0, 'start': 0, 'end': 1},
            {'id': 1, 'start': 3, 'end': 4},
        ]
        metrics = acoustic_evidence.measure_pcm(
            samples, rate, units, {'edge_window_seconds': .1, 'long_gap_seconds': 2})
        self.assertGreater(metrics[0]['performance_break_score'],
                           metrics[1]['performance_break_score'])

    def test_global_alignment_selects_one_best_delivery_per_beat(self):
        def words(text, start, score):
            return [{'i': n, 'w': token, 'start': start + n * .2,
                     'end': start + n * .2 + .15, 'score': score}
                    for n, token in enumerate(text.split())]
        delivered = (words('Alpha section incomplete', 0, .5)
                     + words('Alpha section is complete.', 3, .95)
                     + words('Beta section follows.', 6, .95))
        beats = [{'id': 0, 'tokens': analyze.content_tokens('Alpha section is complete.')},
                 {'id': 1, 'tokens': analyze.content_tokens('Beta section follows.')}]
        cfg = {'alignment_unit_gap': 1, 'alignment_min_score': .3,
               'alignment_residue_score': .4, 'alignment_candidates_per_unit': 2,
               'alignment_complete_bonus': .1, 'alignment_asr_weight': .1}
        result = script_alignment.align(delivered, beats, cfg)
        self.assertEqual([x['unit'] for x in result['selected']], [1, 2])
        self.assertEqual(result['residue_unit_ids'], [0])

    def test_evidence_preserves_independent_transcript_passes(self):
        doc = {'words': [{'w': 'a'}], 'alternate_words': [{'w': 'b'}],
               'consensus_words': [[{'w': 'c'}], [{'w': 'd'}]]}
        self.assertEqual([x['id'] for x in build_evidence.transcript_passes(doc)],
                         ['primary', 'alternate', 'consensus-1', 'consensus-2'])

    def test_region_subtraction(self):
        self.assertEqual(regression.subtract([(0, 10)], [(2, 4), (6, 12)]),
                         [(0, 2), (4, 6)])

    def test_regression_excludes_editorial_and_hard_fails_must_survive(self):
        baseline = {
            'must_remove': [
                {'range': [0, 10], 'kind': 'detectable', 'label': 'retry'},
                {'range': [20, 22], 'kind': 'editorial', 'label': 'preference'},
            ],
            'must_survive': [{'range': [30, 35], 'label': 'clean'}],
        }
        result = regression.evaluate(baseline, [(0, 9.5), (31, 32)], [(31, 32)])
        self.assertEqual((result['caught_ranges'], result['total_ranges']), (1, 1))
        self.assertEqual(result['editorial_count'], 1)
        self.assertEqual(len(result['violations']), 1)

    def test_visual_guard_is_idempotent(self):
        cuts = [{'reason': 'manual', 'start': 1.5, 'end': 3.5,
                 'enabled': True, 'note': 'reviewed'}]
        cfg = {'visual_guard_min_silence': .4, 'visual_tail_hold': .2,
               'visual_head_hold': .12, 'visual_guard_boundary_slop': .05}
        silences = [(1.0, 1.6), (3.4, 4.0)]
        analyze.apply_visual_guards(cuts, silences, cfg)
        once = copy.deepcopy(cuts)
        analyze.apply_visual_guards(cuts, silences, cfg)
        self.assertEqual(cuts, once)

    def test_visual_guard_absorbs_small_rejected_take_onset_leak(self):
        cuts = [{'reason': 'retake', 'start': 10.68, 'end': 12, 'enabled': True}]
        cfg = {'visual_guard_min_silence': .4, 'visual_tail_hold': .2,
               'visual_head_hold': .12, 'visual_guard_boundary_slop': .05,
               'visual_guard_onset_slop': .1}
        analyze.apply_visual_guards(cuts, [(9.8, 10.6)], cfg)
        self.assertAlmostEqual(cuts[0]['start'], 10.0)
        self.assertEqual(cuts[0]['note'].count('[visual silence guard]'), 1)

    def test_performance_gap_requires_positive_slate_evidence(self):
        cfg = {'performance_slate_words': ['good', 'okay', 'ok'],
               'performance_gap_seconds': 2, 'pad_tail': .2, 'pad_head': .12}
        primary = [{'w': 'Done.', 'start': 0, 'end': 1},
                   {'w': 'Next', 'start': 5, 'end': 5.3}]
        self.assertEqual(analyze.detect_performance_gaps(primary, [], cfg), [])
        alternate = [{'w': 'Good.', 'start': 2, 'end': 2.3}]
        self.assertEqual(len(analyze.detect_performance_gaps(primary, alternate, cfg)), 1)

    def test_protected_range_disables_semantic_cut_only(self):
        cuts = [
            {'reason': 'retake', 'start': 10, 'end': 20, 'enabled': True, 'note': ''},
            {'reason': 'silence', 'start': 12, 'end': 13, 'enabled': True, 'note': ''},
        ]
        analyze.apply_protected_ranges(cuts, [{'start': 15, 'end': 16}])
        self.assertFalse(cuts[0]['enabled'])
        self.assertTrue(cuts[1]['enabled'])

    def test_protected_range_covers_reset_and_filler(self):
        cuts = [{'reason': r, 'start': 10, 'end': 20, 'enabled': True, 'note': ''}
                for r in ('reset', 'filler', 'retake')]
        analyze.apply_protected_ranges(cuts, [{'start': 15, 'end': 16}])
        self.assertTrue(all(not c['enabled'] for c in cuts))

    def test_segments_are_exact_complement_of_active_cuts(self):
        doc = {'duration': 10, 'cuts': [
            {'start': 2, 'end': 4, 'enabled': True},
            {'start': 3, 'end': 6, 'enabled': True},
            {'start': 8, 'end': 9, 'enabled': False},
        ]}
        self.assertEqual(common.segments_from_cuts(doc), [(0.0, 2.0), (6.0, 10.0)])

    def test_carry_overrides_preserves_manual_and_both_decisions(self):
        old = {'cuts': [
            {'reason': 'manual', 'start': 1, 'end': 2},
            {'reason': 'retake', 'start': 3, 'end': 4,
             'enabled': True, 'auto_enabled': False},
            {'reason': 'retake', 'start': 5, 'end': 6,
             'enabled': False, 'auto_enabled': True},
        ]}
        fresh = [
            {'reason': 'retake', 'start': 3.1, 'end': 4, 'enabled': False, 'note': ''},
            {'reason': 'retake', 'start': 5.1, 'end': 6, 'enabled': True, 'note': ''},
        ]
        carried, applied, orphaned = analyze.carry_overrides(old, fresh)
        self.assertEqual((applied, orphaned), (2, []))
        self.assertEqual(sum(c['reason'] == 'manual' for c in carried), 1)
        self.assertTrue(fresh[0]['enabled'])
        self.assertFalse(fresh[1]['enabled'])

    def test_promotion_receipt_rejects_stale_candidate(self):
        with tempfile.TemporaryDirectory() as d:
            candidate, cuts = os.path.join(d, 'c'), os.path.join(d, 'cuts')
            with open(candidate, 'wb') as f:
                f.write(b'video')
            with open(cuts, 'wb') as f:
                f.write(b'cuts')
            receipt = {
                'passed': True, 'visual_approved': True, 'warnings': [],
                'candidate_sha256': hashlib.sha256(b'video').hexdigest(),
                'cuts_sha256': hashlib.sha256(b'cuts').hexdigest(),
            }
            self.assertIsNone(promote_candidate.receipt_error(candidate, cuts, receipt))
            with open(candidate, 'wb') as f:
                f.write(b'changed')
            self.assertIn('changed after QA',
                          promote_candidate.receipt_error(candidate, cuts, receipt))

    def test_short_island_never_removes_speech(self):
        cuts = [{'start': 0, 'end': 1, 'enabled': True},
                {'start': 1.3, 'end': 2, 'enabled': True}]
        cfg = {'auto_short_island': .35}
        words = [{'w': 'word', 'start': 1.1, 'end': 1.2}]
        self.assertEqual(analyze.detect_short_islands(words, cuts, cfg), [])

    def test_take_three_inside_sentence_is_not_a_slate(self):
        words = [
            {'i': 0, 'w': 'Your', 'start': 0, 'end': .2},
            {'i': 1, 'w': 'rules', 'start': .2, 'end': .4},
            {'i': 2, 'w': 'take', 'start': .4, 'end': .6},
            {'i': 3, 'w': 'three', 'start': .6, 'end': .8},
            {'i': 4, 'w': 'members.', 'start': .8, 'end': 1.1},
        ]
        cfg = {'reset_phrases_strong': ['take three'],
               'reset_phrases_weak': [], 'pad_tail': .2}
        self.assertEqual(analyze.detect_reset(words, [words], cfg), [])

    def test_script_retake_groups_reworded_attempts(self):
        texts = [('The grass was completely overgrown because', 0),
                 ('The grass was completely overgrown before anyone returned.', 8)]
        words, wi = [], 0
        for body, start in texts:
            for n, token in enumerate(body.split()):
                words.append({'i': wi, 'w': token, 'start': start + n * .2,
                              'end': start + n * .2 + .15})
                wi += 1
        cfg = {'script_retake_min_content_words': 4,
               'script_retake_min_common_words': 3, 'script_retake_score': .55,
               'script_retake_anchor_words': 3, 'script_retake_anchor_span': 5,
               'script_retake_min_anchor_words': 2,
               'script_retake_unit_gap': 1, 'script_retake_window': 20,
               'script_retake_min_cut': .75, 'pad_head': .12}
        cfg['structural_auto_enable'] = True
        cuts = analyze.detect_script_retakes(
            words, 'The grass was completely overgrown before anyone returned.', cfg)
        self.assertEqual(len(cuts), 1)
        self.assertAlmostEqual(cuts[0]['end'], 7.88)


if __name__ == '__main__':
    unittest.main()

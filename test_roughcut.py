#!/usr/bin/env python3
"""Small, dependency-free regression suite for editing invariants."""

import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import analyze
import common


class RoughcutTests(unittest.TestCase):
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

    def test_short_island_never_removes_speech(self):
        cuts = [{'start': 0, 'end': 1, 'enabled': True},
                {'start': 1.3, 'end': 2, 'enabled': True}]
        cfg = {'auto_short_island': .35}
        words = [{'w': 'word', 'start': 1.1, 'end': 1.2}]
        self.assertEqual(analyze.detect_short_islands(words, cuts, cfg), [])


if __name__ == '__main__':
    unittest.main()

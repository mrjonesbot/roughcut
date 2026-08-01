#!/usr/bin/env python3

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import common


class DiscoveryTests(unittest.TestCase):
    def test_discovers_raw_names_without_video_directories(self):
        with tempfile.TemporaryDirectory() as root:
            raw = os.path.join(root, 'raw')
            os.mkdir(raw)
            open(os.path.join(raw, 'nb-yt-04-v1.MOV'), 'wb').close()
            open(os.path.join(raw, 'ignore.mov'), 'wb').close()
            cfg = {'repo': root, 'source_dir': 'raw'}
            found = common.discover_sources(cfg)
            self.assertEqual(list(found), ['04'])
            self.assertEqual(os.path.basename(found['04'][0]), 'nb-yt-04-v1.MOV')

    def test_work_state_lives_in_sibling_episode_directory(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = {'repo': root, 'work_dir': 'roughcut'}
            path = common.work_dir(cfg, 'video-04', create=True)
            self.assertEqual(path, os.path.join(root, 'video-04'))
            self.assertTrue(os.path.isdir(path))

    def test_scripts_are_found_recursively_from_sibling_root(self):
        with tempfile.TemporaryDirectory() as root:
            nested = os.path.join(root, 'scripts', 'internal', 'teleprompter')
            os.makedirs(nested)
            path = os.path.join(nested, 'W4 - Test.txt')
            open(path, 'w').close()
            cfg = {'repo': root, 'script_dir': 'scripts',
                   'teleprompter_dir': 'scripts'}
            self.assertEqual(common.find_scripts(cfg, 'video-04')['teleprompter'], path)


if __name__ == '__main__':
    unittest.main()

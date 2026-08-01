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

    def test_work_state_lives_under_the_configured_output_directory(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = {'repo': root, 'output_dir': 'episodes'}
            path = common.work_dir(cfg, 'video-04', create=True)
            self.assertEqual(path, os.path.join(
                root, 'episodes', 'video-04', 'roughcut-data'))
            self.assertTrue(os.path.isdir(path))

    def test_output_directory_is_configurable_and_never_the_repo_root(self):
        # The rename is the whole point: a config change must move every episode
        # artifact, so nothing may join repo + id directly.
        with tempfile.TemporaryDirectory() as root:
            path = common.work_dir({'repo': root, 'output_dir': 'archive'}, 'video-04')
            self.assertEqual(path, os.path.join(
                root, 'archive', 'video-04', 'roughcut-data'))
            self.assertNotEqual(path, os.path.join(root, 'video-04'))

    def test_episode_directory_contains_video_outputs_above_work_state(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = {'repo': root, 'output_dir': 'episodes', 'state_dir': 'state'}
            self.assertEqual(common.episode_dir(cfg, 'video-04'),
                             os.path.join(root, 'episodes', 'video-04'))
            self.assertEqual(common.work_dir(cfg, 'video-04'),
                             os.path.join(root, 'episodes', 'video-04', 'state'))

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

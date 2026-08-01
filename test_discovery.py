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


if __name__ == '__main__':
    unittest.main()

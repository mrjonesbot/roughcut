#!/usr/bin/env python3
"""Promote a QA-approved candidate while retaining the previous accepted review."""

import argparse
import hashlib
import os
import shutil

import common


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def receipt_error(candidate, cuts, receipt):
    if not receipt.get('passed') or not receipt.get('visual_approved'):
        return 'Candidate QA has not passed with visual approval.'
    if receipt.get('warnings') and not receipt.get('warnings_acknowledged'):
        return 'Candidate transcript warnings have not been acknowledged.'
    if receipt.get('candidate_sha256') != sha256(candidate):
        return 'Candidate changed after QA; run qa_candidate.py again.'
    if receipt.get('cuts_sha256') != sha256(cuts):
        return 'cuts.json changed after QA; render and review a new candidate.'
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('id')
    args = ap.parse_args()
    cfg = common.load_config()
    episode = os.path.join(cfg['repo'], args.id)
    candidate = os.path.join(episode, 'roughcut-candidate.mp4')
    accepted = os.path.join(episode, 'roughcut.mp4')
    previous = os.path.join(episode, 'roughcut-previous.mp4')
    if not os.path.exists(candidate):
        raise SystemExit('No QA candidate: %s' % candidate)
    cuts = os.path.join(common.work_dir(cfg, args.id), 'cuts.json')
    receipt_path = os.path.join(common.work_dir(cfg, args.id), 'candidate-qa.json')
    if not os.path.exists(receipt_path):
        raise SystemExit('Candidate has no QA receipt. Run qa_candidate.py first.')
    receipt = common.read_json(receipt_path)
    error = receipt_error(candidate, cuts, receipt)
    if error:
        raise SystemExit(error)
    if os.path.exists(accepted):
        shutil.copy2(accepted, previous)
    os.replace(candidate, accepted)
    shutil.copy2(cuts, os.path.join(episode, 'roughcut-approved-cuts.json'))
    print('promoted %s; previous review retained as %s'
          % (os.path.relpath(accepted, cfg['repo']),
             os.path.relpath(previous, cfg['repo'])))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Build the deterministic evidence layer consumed by structural editing stages."""

import argparse
import hashlib
import json
import os
import subprocess
import sys

import analyze
import acoustic_evidence
import common
import residue_analysis
import script_alignment
import take_scoring
import transcript_anomalies
import visual_evidence

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA_VERSION = 1


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def transcript_passes(words_doc):
    passes = [{'id': 'primary', 'words': words_doc.get('words') or []}]
    if words_doc.get('alternate_words'):
        passes.append({'id': 'alternate', 'words': words_doc['alternate_words']})
    for i, words in enumerate(words_doc.get('consensus_words') or [], 1):
        passes.append({'id': 'consensus-%d' % i, 'words': words})
    return passes


def collect_ctc_witness(evidence, cfg, work):
    c = cfg['transcript_anomalies']
    spans = transcript_anomalies.witness_spans(
        evidence['transcript_anomalies']['passes'], c)
    if not c.get('ctc_enabled') or not spans:
        return {'status': 'disabled_or_no_anomalies', 'regions': []}
    fingerprint = {'source_sha256': evidence['source']['sha256'], 'spans': spans}
    cache = os.path.join(work, 'roughcut-ctc-cache.json')
    if os.path.exists(cache):
        cached = common.read_json(cache)
        if cached.get('fingerprint') == fingerprint:
            return cached['result']
    cmd = [os.path.expanduser(c['ctc_python']), os.path.join(HERE, 'ctc_witness.py'),
           os.path.join(cfg['repo'], evidence['source']['path']), json.dumps(spans)]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode:
        return {'status': 'error', 'regions': [], 'error': proc.stderr[-2000:]}
    result = json.loads(proc.stdout)
    result['status'] = 'collected'
    common.write_json(cache, {'fingerprint': fingerprint, 'result': result})
    return result


def build(cfg, episode_id, words_doc, cuts_doc, silences, scripts):
    script_items = []
    for kind in ('teleprompter', 'planning'):
        path = scripts.get(kind)
        if not path:
            continue
        with open(path) as f:
            text = f.read()
        item = {
            'kind': kind, 'path': os.path.relpath(path, cfg['repo']),
            'sha256': sha256(path), 'text': text,
        }
        if kind == 'teleprompter':
            item['beats'] = [
                {'id': i, 'text': beat, 'tokens': analyze.content_tokens(beat)}
                for i, beat in enumerate(analyze.script_beats(text))
            ]
        script_items.append(item)
    evidence = {
        'schema_version': SCHEMA_VERSION,
        'episode': episode_id,
        'source': {
            'path': os.path.relpath(words_doc['source'], cfg['repo']),
            'sha256': sha256(words_doc['source']),
            'duration': words_doc['duration'], 'fps': words_doc['fps'],
            'fps_rational': words_doc['fps_rational'], 'frames': words_doc['frames'],
        },
        'transcripts': transcript_passes(words_doc),
        'scripts': script_items,
        'audio': {'silences': [[round(a, 3), round(b, 3)] for a, b in silences]},
        'visual': {'status': 'pending', 'unit_metrics': []},
        'decisions': {
            'cuts_sha256': None,
            'cuts': cuts_doc['cuts'],
            'protected_ranges': cuts_doc.get('protected_ranges', []),
        },
    }
    anomaly_passes = []
    for transcript in evidence['transcripts']:
        result = transcript_anomalies.seconds_per_character(
            transcript['words'], cfg['transcript_anomalies'])
        anomaly_passes.append(dict(id=transcript['id'], **result))
    evidence['transcript_anomalies'] = {
        'authority': 'evidence_only', 'passes': anomaly_passes,
        'ctc_witness': {'status': 'pending', 'regions': []},
    }
    teleprompter = next((x for x in script_items if x['kind'] == 'teleprompter'), None)
    if teleprompter:
        evidence['alignment'] = script_alignment.align(
            words_doc['words'], teleprompter['beats'], cfg['alignment'])
    else:
        evidence['alignment'] = {'status': 'no_teleprompter'}
    if evidence['alignment'].get('units'):
        evidence['audio']['unit_metrics'] = acoustic_evidence.analyze_source(
            words_doc['source'], evidence['alignment']['units'], cfg['acoustic'])
    else:
        evidence['audio']['unit_metrics'] = []
    if cfg['visual_evidence'].get('enabled') and evidence['alignment'].get('units'):
        evidence['visual'] = visual_evidence.analyze_source(
            words_doc['source'], evidence['alignment']['units'], cfg['visual_evidence'],
            os.path.join(common.work_dir(cfg, episode_id), 'roughcut-visual-cache.json'))
        evidence['visual']['status'] = 'collected'
        evidence['visual']['transitions'] = visual_evidence.score_transitions(
            cuts_doc['cuts'], evidence['visual']['observations'])
    if evidence['alignment'].get('candidates'):
        evidence['take_scoring'] = take_scoring.score(
            evidence['alignment'], evidence['audio']['unit_metrics'], cfg['take_scoring'])
    else:
        evidence['take_scoring'] = {'status': 'no_alignment_candidates'}
    evidence['residue_analysis'] = residue_analysis.analyze(
        evidence['alignment'], evidence['take_scoring'],
        evidence['audio'].get('unit_metrics', []),
        evidence['visual'].get('unit_metrics', []),
        evidence['decisions']['protected_ranges'], cfg['residue_analysis'])
    return evidence


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('id')
    args = ap.parse_args()
    cfg = common.load_config()
    work = common.work_dir(cfg, args.id)
    words_path, cuts_path = os.path.join(work, 'words.json'), os.path.join(work, 'cuts.json')
    if not os.path.exists(words_path) or not os.path.exists(cuts_path):
        raise SystemExit('Evidence requires words.json and cuts.json for %s' % args.id)
    words_doc, cuts_doc = common.read_json(words_path), common.read_json(cuts_path)
    silences = analyze.source_silences(words_doc['source'], cuts_doc['config'])
    evidence = build(cfg, args.id, words_doc, cuts_doc, silences,
                     common.find_scripts(cfg, args.id))
    evidence['transcript_anomalies']['ctc_witness'] = collect_ctc_witness(
        evidence, cfg, work)
    evidence['decisions']['cuts_sha256'] = sha256(cuts_path)
    output = os.path.join(work, 'roughcut-evidence.json')
    common.write_json(output, evidence)
    print('evidence: %s (%d transcript passes, %d script assets, %d audio silences)'
          % (os.path.relpath(output, cfg['repo']), len(evidence['transcripts']),
             len(evidence['scripts']), len(evidence['audio']['silences'])))


if __name__ == '__main__':
    sys.exit(main())

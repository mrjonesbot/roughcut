#!/usr/bin/env python3
"""Decode selected source regions with frame-synchronous wav2vec2 CTC."""

import argparse
import json
import os
import subprocess
import tempfile

import torch
import torchaudio


def decode(emission, labels, start, duration):
    indices = torch.argmax(emission[0], dim=-1).tolist()
    frame_seconds = duration / max(1, len(indices))
    words, chars, char_start, prior = [], [], None, None
    for frame, index in enumerate(indices):
        if index == prior:
            continue
        prior = index
        if index == 0:
            continue
        token = labels[index]
        if token == '|':
            if chars:
                words.append({'word': ''.join(chars).lower(),
                              'start': round(start + char_start * frame_seconds, 3),
                              'end': round(start + frame * frame_seconds, 3)})
                chars, char_start = [], None
            continue
        if char_start is None:
            char_start = frame
        chars.append(token)
    if chars:
        words.append({'word': ''.join(chars).lower(),
                      'start': round(start + char_start * frame_seconds, 3),
                      'end': round(start + len(indices) * frame_seconds, 3)})
    return words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source')
    ap.add_argument('spans_json')
    args = ap.parse_args()
    spans = json.loads(args.spans_json)
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    model = bundle.get_model().eval()
    labels = bundle.get_labels()
    results = []
    with tempfile.TemporaryDirectory(prefix='roughcut-ctc-') as tmp:
        for index, (start, end) in enumerate(spans):
            wav = os.path.join(tmp, '%03d.wav' % index)
            subprocess.check_call([
                'ffmpeg', '-y', '-v', 'error', '-ss', str(start), '-to', str(end),
                '-i', args.source, '-map', '0:a:0', '-ar', str(bundle.sample_rate),
                '-ac', '1', '-c:a', 'pcm_s16le', wav])
            waveform, sample_rate = torchaudio.load(wav)
            if sample_rate != bundle.sample_rate:
                waveform = torchaudio.functional.resample(
                    waveform, sample_rate, bundle.sample_rate)
            with torch.inference_mode():
                emission, _ = model(waveform)
            duration = waveform.shape[-1] / float(bundle.sample_rate)
            words = decode(emission, labels, start, duration)
            results.append({'start': start, 'end': end,
                            'text': ' '.join(x['word'] for x in words), 'words': words})
    print(json.dumps({'model': 'WAV2VEC2_ASR_BASE_960H', 'regions': results}))


if __name__ == '__main__':
    main()

"""Deterministic low-rate face, eye, motion and mouth-region evidence."""

import os
import json
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '.vision39-deps'))
import cv2
import numpy as np


def aggregate(units, observations):
    out = []
    for unit in units:
        hits = [x for x in observations if unit['start'] <= x['time'] <= unit['end']]
        if not hits:
            out.append({'unit_id': unit['id'], 'samples': 0, 'status': 'unsampled'})
            continue
        faces = [x for x in hits if x['face_present']]
        def avg(key, rows=hits):
            values = [x[key] for x in rows if x.get(key) is not None]
            return round(sum(values) / len(values), 5) if values else None
        face_fraction = len(faces) / float(len(hits))
        eyes_fraction = sum(x.get('eyes', 0) >= 2 for x in faces) / float(max(1, len(faces)))
        offset = avg('face_center_offset', faces) or 0.0
        off_camera = min(1.0, .55 * (1 - face_fraction) + .25 * (1 - eyes_fraction)
                         + .20 * min(1.0, offset / .18))
        out.append({
            'unit_id': unit['id'], 'samples': len(hits),
            'face_presence': round(face_fraction, 5),
            'eyes_presence': round(eyes_fraction, 5),
            'face_center_offset': round(offset, 5),
            'frame_motion': avg('frame_motion'), 'mouth_motion': avg('mouth_motion', faces),
            'off_camera_score': round(off_camera, 5),
        })
    return out


def score_transitions(cuts, observations, window=.75):
    out = []
    for cut in cuts:
        if not cut.get('enabled', True):
            continue
        before = [x for x in observations if cut['start'] - window <= x['time'] <= cut['start']]
        after = [x for x in observations if cut['end'] <= x['time'] <= cut['end'] + window]
        if not before or not after:
            continue
        left, right = before[-1], after[0]
        center_jump = abs((left.get('face_center_x') or .5) - (right.get('face_center_x') or .5))
        risk = (.35 * left['visual_anomaly_score'] + .35 * right['visual_anomaly_score']
                + .20 * min(1.0, center_jump / .15)
                + .10 * min(1.0, (left['frame_motion'] + right['frame_motion']) / .08))
        out.append({'cut_id': cut.get('id'), 'start': cut['start'], 'end': cut['end'],
                    'face_center_jump': round(center_jump, 5),
                    'transition_risk': round(risk, 5)})
    return out


def analyze_source(source, units, cfg, cache_path=None):
    fingerprint = {'source_size': os.path.getsize(source),
                   'source_mtime_ns': os.stat(source).st_mtime_ns,
                   'units': [[x['start'], x['end']] for x in units], 'config': cfg}
    if cache_path and os.path.exists(cache_path):
        with open(cache_path) as f:
            cached = json.load(f)
        if cached.get('fingerprint') == fingerprint:
            return cached['result']
    width, height, fps = cfg['width'], cfg['height'], cfg['sample_fps']
    frame_bytes = width * height
    cmd = ['ffmpeg', '-v', 'error', '-i', source, '-vf',
           'fps=%s,scale=%d:%d' % (fps, width, height),
           '-pix_fmt', 'gray', '-f', 'rawvideo', '-']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    face_model = cv2.CascadeClassifier(os.path.join(
        cv2.data.haarcascades, 'haarcascade_frontalface_default.xml'))
    eye_model = cv2.CascadeClassifier(os.path.join(
        cv2.data.haarcascades, 'haarcascade_eye_tree_eyeglasses.xml'))
    observations, prior_frame, prior_mouth, index = [], None, None, 0
    while True:
        data = proc.stdout.read(frame_bytes)
        if len(data) != frame_bytes:
            break
        frame = np.frombuffer(data, dtype=np.uint8).reshape((height, width))
        faces = face_model.detectMultiScale(frame, 1.1, 4, minSize=(50, 50))
        face = max(faces, key=lambda x: x[2] * x[3]) if len(faces) else None
        item = {'time': round(index / float(fps), 3), 'face_present': face is not None,
                'eyes': 0, 'face_center_offset': None, 'mouth_motion': None,
                'frame_motion': round(float(np.mean(cv2.absdiff(frame, prior_frame))) / 255.0, 6)
                if prior_frame is not None else 0.0}
        if face is not None:
            x, y, w, h = [int(v) for v in face]
            item['face_center_x'] = round((x + w / 2.0) / width, 6)
            item['face_center_offset'] = abs((x + w / 2.0) / width - .5)
            upper = frame[y:y + h // 2, x:x + w]
            item['eyes'] = len(eye_model.detectMultiScale(upper, 1.1, 4, minSize=(12, 12)))
            mouth = cv2.resize(frame[y + h // 2:y + h, x:x + w], (64, 32))
            if prior_mouth is not None:
                item['mouth_motion'] = round(float(np.mean(cv2.absdiff(mouth, prior_mouth))) / 255.0, 6)
            prior_mouth = mouth
        else:
            prior_mouth = None
        observations.append(item)
        prior_frame, index = frame, index + 1
    code = proc.wait()
    if code:
        raise RuntimeError('ffmpeg visual sampling failed with exit %d' % code)
    for item in observations:
        no_face = 0.0 if item['face_present'] else 1.0
        no_eyes = 0.0 if item.get('eyes', 0) >= 2 else 1.0
        offset = min(1.0, (item.get('face_center_offset') or 0.0) / .18)
        motion = min(1.0, item['frame_motion'] / cfg['high_motion_fraction'])
        item['visual_anomaly_score'] = round(
            .45 * no_face + .15 * no_eyes + .15 * offset + .25 * motion, 5)
    result = {'sample_fps': fps, 'frame_count': len(observations),
              'observations': observations,
              'unit_metrics': aggregate(units, observations)}
    if cache_path:
        with open(cache_path, 'w') as f:
            json.dump({'fingerprint': fingerprint, 'result': result}, f, indent=2)
            f.write('\n')
    return result

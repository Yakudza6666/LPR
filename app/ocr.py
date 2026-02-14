from __future__ import annotations

import re

import cv2
import numpy as np
import pytesseract

PLATE_REGEX = re.compile(r'^\d{2}[A-Z]\d{3}[A-Z]{2}$')

COMMON_MAP_DIGIT = {
    'O': '0',
    'Q': '0',
    'D': '0',
    'I': '1',
    'L': '1',
    'Z': '2',
    'S': '5',
    'B': '8',
}
COMMON_MAP_ALPHA = {
    '0': 'O',
    '1': 'I',
    '2': 'Z',
    '5': 'S',
    '8': 'B',
}


def _clean_text(raw: str) -> str:
    return ''.join(ch for ch in raw.upper() if ch.isalnum())


def _normalize_by_position(text: str) -> str:
    if len(text) < 8:
        return text
    text = text[:8]
    chars = list(text)
    digit_pos = {0, 1, 3, 4, 5}
    alpha_pos = {2, 6, 7}

    for i, ch in enumerate(chars):
        if i in digit_pos:
            chars[i] = COMMON_MAP_DIGIT.get(ch, ch)
        elif i in alpha_pos:
            chars[i] = COMMON_MAP_ALPHA.get(ch, ch)
    return ''.join(chars)


def _candidate_variants(cleaned: str) -> list[str]:
    variants = []
    if len(cleaned) >= 8:
        for i in range(0, len(cleaned) - 7):
            chunk = cleaned[i:i + 8]
            variants.append(_normalize_by_position(chunk))
    return variants


def read_plate_text(preprocessed_roi: np.ndarray) -> tuple[str | None, float]:
    if preprocessed_roi.size == 0:
        return None, 0.0

    config = '--oem 1 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
    data = pytesseract.image_to_data(preprocessed_roi, output_type=pytesseract.Output.DICT, config=config)

    tokens = []
    confs = []
    for txt, conf in zip(data.get('text', []), data.get('conf', [])):
        if txt.strip():
            tokens.append(txt.strip())
            try:
                confs.append(float(conf))
            except ValueError:
                pass

    raw_text = _clean_text(''.join(tokens))
    candidates = _candidate_variants(raw_text)

    for c in candidates:
        if PLATE_REGEX.fullmatch(c):
            avg_conf = max(0.0, min(1.0, (sum(confs) / max(len(confs), 1)) / 100.0))
            return c, avg_conf

    # second pass with inverse if first pass fails
    inv = cv2.bitwise_not(preprocessed_roi)
    raw2 = _clean_text(pytesseract.image_to_string(inv, config=config))
    for c in _candidate_variants(raw2):
        if PLATE_REGEX.fullmatch(c):
            return c, 0.55

    return None, 0.0

# qauantization to int8 logic reused for LSTM CNN and Linear models

import numpy as np

def quantize_int8(w, levels = 127):

    s = np.max(np.abs(w)) / levels
    if s == 0: s = 1.0    # all weights are 0 means all q are 0

    q = np.clip(np.round(w/s), -levels, levels).astype(np.int8)

    return q, s


def dequantize(q, s):
    return q.astype(np.float32) * s

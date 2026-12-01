#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Cosine similarity between two embed_bench.py outputs: python3 compare.py ref.npz other.npz"""
import sys
import numpy as np

def cs(A, B):
    c = np.sum(A * B, 1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
    return f'mean {c.mean():.4f} min {c.min():.4f}'

a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
print(f'queries: {cs(a["Q"], b["Q"])} | docs: {cs(a["D"], b["D"])}')

#!/usr/bin/env python3
"""Summarize ggml-opencl cl_profiling.csv: GPU time per op and per kernel.
Usage: python3 prof_sum.py cl_profiling.csv"""
import csv, sys, collections
by_op = collections.Counter(); by_k = collections.Counter(); n_op = collections.Counter(); n_k = collections.Counter()
total = 0.0; rows = 0
with open(sys.argv[1]) as f:
    r = csv.reader(f); next(r)
    for row in r:
        op, k, ms = row[0].strip(), row[1].strip(), float(row[2])
        opn = op.split('(')[0].split(' ')[0]
        by_op[opn] += ms; n_op[opn] += 1; by_k[k] += ms; n_k[k] += 1; total += ms; rows += 1
print(f"kernels: {rows}, GPU time total: {total:.1f} ms")
print("\nby op (name before '('):")
for k, v in by_op.most_common(25): print(f"  {v:9.1f} ms {100*v/total:5.1f}%  n={n_op[k]:5d}  {k}")
print("\nby kernel:")
for k, v in by_k.most_common(25): print(f"  {v:9.1f} ms {100*v/total:5.1f}%  n={n_k[k]:5d}  {k}")

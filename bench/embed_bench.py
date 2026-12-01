#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Speed and vectors of a running llama-server (--embedding --pooling last) for Qwen3-Embedding.

Encodes queries (with the model's query instruction) and documents the same way as
sentence-transformers: tokenize without special tokens, cut to MAX_TOKENS - 1, append EOS,
take the last token's embedding and L2-normalize it.

  python3 embed_bench.py --url http://127.0.0.1:8080 --queries q.txt --docs d.txt --out gpu.npz [--pid PID]

q.txt / d.txt: one text per line (or a JSON list of strings). Prints one JSON line with
the average time per query and per document, and the server's peak RSS when --pid is given.
"""
import argparse, json, time, urllib.request
import numpy as np

EOS = 151643          # <|endoftext|> of Qwen3
MAX_TOKENS = 512
Q_PREFIX = 'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:'

def load(path):
    text = open(path, encoding='utf-8').read()
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return [str(x) for x in data]
    except ValueError:
        pass
    return [l for l in text.splitlines() if l.strip()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True)
    ap.add_argument('--queries', required=True)
    ap.add_argument('--docs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--pid', type=int)
    a = ap.parse_args()
    url = a.url.rstrip('/')

    def call(path, body):
        r = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(r, timeout=900) as x:
            return json.loads(x.read())

    def enc(text, query=False):
        ids = call('/tokenize', {'content': (Q_PREFIX if query else '') + text, 'add_special': False})['tokens']
        ids = ids[:MAX_TOKENS - 1] + [EOS]
        e = call('/embedding', {'content': ids})
        v = np.asarray(e[0]['embedding'] if isinstance(e, list) else e['embedding'], dtype=np.float32)
        if v.ndim == 2:
            v = v[-1]
        return v / np.linalg.norm(v), len(ids)

    qs, ds = load(a.queries), load(a.docs)
    enc('warm-up', True)
    t = time.time(); Q = np.array([enc(q, True)[0] for q in qs]); tq = time.time() - t
    t = time.time(); D = [enc(d) for d in ds]; td = time.time() - t
    np.savez(a.out, Q=Q, D=np.array([v for v, _ in D]))
    res = dict(queries=len(qs), q_avg_s=round(tq / len(qs), 3), docs=len(ds), doc_avg_s=round(td / len(ds), 3),
               doc_avg_tokens=round(sum(n for _, n in D) / len(D)))
    if a.pid:
        hwm = [l for l in open(f'/proc/{a.pid}/status') if l.startswith('VmHWM')][0].split()[1]
        res['server_peak_rss_mb'] = int(hwm) // 1024
    print(json.dumps(res), flush=True)

if __name__ == '__main__':
    main()

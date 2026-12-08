#!/usr/bin/env python3
"""Inspect what ingestion stored in a ChromaDB collection (read-only).

Examples (defaults match your settings: data/chroma_db, document_chunks):
  python inspect.py summary
  python inspect.py grep "sales@"            # case-insensitive text search
  python inspect.py show --doc "manual_a"    # all chunks of one document
  python inspect.py dupes                    # identical chunks across documents
  python inspect.py export chunks.csv        # everything to CSV

Tip: stop the app first, or point --path at a COPY of the chroma_db folder.
"""
import argparse
import csv
import os
import re
import sys
from collections import Counter, defaultdict

# Avoid shadowing Python's stdlib `inspect` module when importing chromadb/typing_extensions
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _HERE]

import chromadb


def load(path, name):
    client = chromadb.PersistentClient(path=path)
    try:
        return client.get_collection(name)
    except Exception:
        names = [getattr(c, "name", c) for c in client.list_collections()]
        print(f"Collection {name!r} not found. Available: {names}")
        sys.exit(1)


def iter_chunks(col, batch=500):
    total = col.count()
    for off in range(0, total, batch):
        r = col.get(limit=batch, offset=off, include=["documents", "metadatas"])
        for cid, doc, meta in zip(r["ids"], r["documents"], r["metadatas"]):
            yield cid, doc or "", meta or {}


def guess_source_key(metas, forced=None):
    if forced:
        return forced
    keys = Counter(k for m in metas for k in m)
    for hint in ("filename", "source", "file", "doc", "title", "name"):
        for k in keys:
            if hint in k.lower():
                return k
    return None


def norm(text):
    return re.sub(r"\s+", " ", text).strip().lower()


def cmd_summary(col, a):
    chunks = list(iter_chunks(col))
    metas = [m for _, _, m in chunks]
    print(f"Total chunks: {len(chunks)}")
    keys = Counter(k for m in metas for k in m)
    print("Metadata keys:", dict(keys))
    lengths = [len(d) for _, d, _ in chunks] or [0]
    print(f"Chunk length (chars): min={min(lengths)} "
          f"avg={sum(lengths)//len(lengths)} max={max(lengths)}")
    key = guess_source_key(metas, a.source_key)
    if key:
        per_doc = Counter(str(m.get(key)) for m in metas)
        print(f"\nChunks per document (by {key!r}): {len(per_doc)} documents")
        for name, n in per_doc.most_common():
            print(f"  {n:5d}  {name}")
    else:
        print("\nNo source-like metadata key found; use --source-key.")


def cmd_grep(col, a):
    pat = re.compile(re.escape(a.text), re.I)
    hits = 0
    for cid, doc, meta in iter_chunks(col):
        if pat.search(doc):
            hits += 1
            if hits <= a.limit:
                print(f"--- {cid}  {meta}")
                print(doc[: a.width], "\n")
    print(f"Chunks containing {a.text!r}: {hits}")
    if hits == 0:
        print("Not in the index: check extraction/OCR output, not retrieval.")


def cmd_show(col, a):
    chunks = list(iter_chunks(col))
    key = guess_source_key([m for _, _, m in chunks], a.source_key)
    n = 0
    for cid, doc, meta in chunks:
        if a.doc.lower() in str(meta.get(key, "")).lower():
            n += 1
            print(f"=== chunk {n}  id={cid}  {meta}  ({len(doc)} chars)")
            print(doc[: a.width], "\n")
    print(f"Chunks shown: {n}")


def cmd_dupes(col, a):
    groups = defaultdict(list)
    chunks = list(iter_chunks(col))
    key = guess_source_key([m for _, _, m in chunks], a.source_key)
    for cid, doc, meta in chunks:
        groups[norm(doc)].append(str(meta.get(key, cid)))
    repeated = {t: d for t, d in groups.items() if len(d) > 1}
    dup_chunks = sum(len(d) for d in repeated.values())
    print(f"Distinct texts: {len(groups)} of {len(chunks)} chunks")
    print(f"Chunks whose exact text appears more than once: {dup_chunks}")
    for text, docs in sorted(repeated.items(), key=lambda x: -len(x[1]))[: a.limit]:
        print(f"\n[{len(docs)} copies] {text[:160]}...")


def cmd_export(col, a):
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "metadata", "chars", "text"])
        for cid, doc, meta in iter_chunks(col):
            w.writerow([cid, meta, len(doc), doc])
    print("Wrote", a.out)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--path", default="data/chroma_db")
    p.add_argument("--collection", default="document_chunks")
    p.add_argument("--source-key", default=None, help="metadata key holding the document name")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("summary").set_defaults(fn=cmd_summary)
    g = sub.add_parser("grep"); g.add_argument("text")
    g.add_argument("--limit", type=int, default=10)
    g.add_argument("--width", type=int, default=600); g.set_defaults(fn=cmd_grep)
    s = sub.add_parser("show"); s.add_argument("--doc", required=True)
    s.add_argument("--width", type=int, default=600); s.set_defaults(fn=cmd_show)
    d = sub.add_parser("dupes"); d.add_argument("--limit", type=int, default=10)
    d.set_defaults(fn=cmd_dupes)
    e = sub.add_parser("export"); e.add_argument("out"); e.set_defaults(fn=cmd_export)
    a = p.parse_args()
    a.fn(load(a.path, a.collection), a)


if __name__ == "__main__":
    main()
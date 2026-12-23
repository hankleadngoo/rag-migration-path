"""Kiểm thử bộ chấm trên code gốc của các thư viện trong RAG_LIBS.

Ghép phần code gốc vào vị trí gọi rồi chấm ở phiên bản mà KB khuyên dùng API mới:
mẫu O (gọi API cũ) phải ra `outdated`, mẫu U (gọi API mới) phải ra `correct`.

  RAG_LIBS=scipy,seaborn python -X utf8 evaluation/test_original.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import LIBS, mappings  # noqa: E402
from evaluation.score import judge  # noqa: E402
from kb.timeline import snapshots  # noqa: E402
from retrieval.data import split  # noqa: E402
from retrieval.sites import add_site  # noqa: E402
from run_m1m2 import PER_MAPPING  # noqa: E402

if __name__ == "__main__":
    truth = snapshots()[-1][0]
    rows = [r for r in map(add_site, split(PER_MAPPING, 150)[0]) if r]
    failed = 0
    for lib in LIBS:
        bad, n = [], 0
        for r in (x for x in rows if x["lib"] == lib):
            vs = [s["version"] for s in truth.path[r["mapping_id"]] if truth.advice(r["mapping_id"], s["version"]) == "replacement"]
            if not vs:
                continue
            n += 1
            got = judge(truth, r, vs[-1], r["function"][len(r["site"]):])["outcome"]
            if got != ("correct" if r["side"] == "U" else "outdated"):
                bad.append((r["id"], got, mappings()[r["mapping_id"]]["seed"]["deprecated_api"]))
        failed += len(bad)
        print(f"{lib:13} {n - len(bad)}/{n} dòng gốc được chấm đúng", bad[:5])
    if failed:
        sys.exit(1)
    print("đạt")

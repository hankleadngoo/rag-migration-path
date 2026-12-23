"""Rà KB với migration_path/<lib>/api_source_tracks.json: ở MỌI bản phát hành, trạng thái và chữ ký KB trả về có khớp nguồn không.

  python -X utf8 evaluation/audit_kb.py [--original]   (--original: bỏ kb/corrections.json, rà đúng dữ liệu gốc)
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from common import LIBS, ROOT, load, vkey  # noqa: E402

TRACKS = ROOT.parent / "migration_path"


def main(original):
    if original:
        real = common.load
        common.load = lambda p: [] if Path(p).name == "corrections.json" else real(p)
    from common import mappings
    from kb.store import MigrationPathKB
    kb = MigrationPathKB()
    for i, m in mappings().items():
        for s in m["milestones"]:
            kb.ingest(i, s)
    total, bad, skipped = Counter(), [], Counter()
    for lib in LIBS:
        for t in load(TRACKS / lib / "api_source_tracks.json"):
            mid, m = t["mapping_id"], mappings()[t["mapping_id"]]
            first = min((s["version"] for s in m["milestones"]), key=vkey)
            for a in t["api_states"]:
                truth = {v["version"]: v["signatures"] for v in a["versions"]}
                cov = a["coverage"]
                skipped[lib, "nguồn không xác định"] += len(cov["unresolved_versions"])
                for v in list(truth) + cov["absent_versions"]:
                    if vkey(v) < vkey(first):
                        skipped[lib, "trước mốc đầu"] += 1
                        continue
                    st = kb.state(mid, v)[a["api"]]
                    there = st["status"] in ("active", "deprecated")
                    total[lib, "trạng thái"] += 1
                    if there != (v in truth):
                        bad.append((lib, mid, a["api"], v, f"KB {st['status']}, nguồn {'có' if v in truth else 'không có'}"))
                    elif there and a["role"] == "deprecated_api" and m["deprecated_version"] and \
                            (st["status"] == "deprecated") != (vkey(v) >= vkey(m["deprecated_version"])):
                        bad.append((lib, mid, a["api"], v, f"KB {st['status']}, deprecated từ {m['deprecated_version']}"))
                    if there and v in truth:
                        total[lib, "chữ ký"] += 1
                        if st["signatures"] != truth[v]:
                            bad.append((lib, mid, a["api"], v, f"chữ ký KB {str(st['signatures'])[:150]} | nguồn {str(truth[v])[:150]}"))
    print("đã so:", dict(total), "\nbỏ qua:", dict(skipped), "\nlệch:", len(bad))
    groups = {}
    for lib, mid, api, v, why in bad:
        groups.setdefault((lib, mid, api, why), []).append(v)
    for k, vs in groups.items():
        print(" ", *k, "| các bản:", vs if len(vs) < 9 else f"{vs[0]}..{vs[-1]} ({len(vs)} bản)")


if __name__ == "__main__":
    main("--original" in sys.argv)

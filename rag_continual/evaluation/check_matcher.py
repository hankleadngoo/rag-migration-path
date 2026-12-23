"""Kiểm định bộ chấm bằng chính nhãn có sẵn: API của dòng gốc và danh sách `versions` hợp lệ."""
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, LIBS, load, mappings  # noqa: E402
from evaluation.api_match import bind, family_apis, find_calls  # noqa: E402
from retrieval.data import mapping_ids  # noqa: E402


def main():
    rng = random.Random(0)
    for lib in LIBS:
        for side in "OU":
            rows = load(DATA / lib / f"{side}_all.json")
            rows = rng.sample(rows, min(1500, len(rows)))
            ok, sig, wrong = 0, Counter(), []
            for r in rows:
                mids = mapping_ids(lib, r)
                deps, rep = family_apis((lib, r["replacement api"]))
                calls = find_calls(r["api_call"], lib, deps + [rep], r["alias dict"])
                want = r["deprecated api"] if side == "O" else [rep]
                hit = [c for c in calls if c[0] in want]
                ok += bool(hit)
                if not hit:
                    wrong.append((r["api_call"][:70], want[0], [c[0] for c in calls]))
                    continue
                if len(r["versions"]) < 2:
                    continue  # mẫu crawl kèm pin chỉ ghi phiên bản quan sát được, không phải mọi bản tương thích
                m = mappings()[mids[0]]
                for s in m["milestones"]:
                    st = {a["name"]: a for a in s["api_states"]}.get(hit[0][0])
                    if st and st["status"] in ("active", "deprecated"):
                        b = bind(hit[0][2], st["signatures"])
                        if b is not None:
                            sig[(s["version"] in r["versions"]) == b] += 1
            agree = sig[True] / max(1, sum(sig.values()))
            print(f"{lib:13} {side} nhận diện đúng {ok/len(rows):6.1%}  khớp nhãn versions {agree:6.1%}  vd sai {wrong[:3]}")


if __name__ == "__main__":
    main()

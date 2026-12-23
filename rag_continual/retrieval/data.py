"""Chia O_all/U_all thành tập truy vấn (test) và tập ví dụ lời gọi dùng làm khoá truy hồi (index)."""
import random
import re
from functools import lru_cache

from common import DATA, LIBS, load

MIN_PREFIX, MAX_PREFIX = 60, 6000


@lru_cache(None)
def _by_pair(lib):
    """Đọc thẳng file của thư viện, để tra được cả thư viện không nằm trong RAG_LIBS."""
    return {(m["seed"]["deprecated_api"], m["seed"]["replacement_api"]): m["mapping_id"]
            for m in load(DATA / lib / "migration_evolution.json")}


def mapping_ids(lib, row):
    return [_by_pair(lib)[(d, row["replacement api"])] for d in row["deprecated api"]
            if (d, row["replacement api"]) in _by_pair(lib)]


def func_key(row):
    """Các bản fork thường giữ nguyên tên hàm; gom theo tên để test và index không chung hàm."""
    m = re.search(r"def\s+(\w+)", row["function"])
    return m.group(1) if m else row["function"][:80]


def split(per_mapping=3, per_index=150, seed=0):
    """Mẫu của mỗi thư viện không phụ thuộc việc chạy cùng thư viện nào.

    numpy rồi pandas dùng chung một bộ sinh số như đợt chạy đầu, để giữ nguyên mẫu đã dùng; các thư viện khác mỗi thư viện một bộ riêng."""
    test, index, legacy = [], [], random.Random(seed)
    for lib in [x for x in ("numpy", "pandas") if x in LIBS or (x == "numpy" and "pandas" in LIBS)] + \
            [x for x in LIBS if x not in ("numpy", "pandas")]:
        rng = legacy if lib in ("numpy", "pandas") else random.Random(f"{seed}:{lib}")
        if lib not in LIBS:  # chỉ để bộ sinh số đi qua đúng các bước như đợt đầu
            _pick(lib, rng, per_mapping, per_index)
            continue
        t, i = _pick(lib, rng, per_mapping, per_index)
        test += t
        index += i
    held = {(r["lib"], r["func"]) for r in test}
    return test, [r for r in index if (r["lib"], r["func"]) not in held]


def _pick(lib, rng, per_mapping, per_index):
    test, index = [], []
    for side in "OU":
        groups, seen = {}, set()
        for n, r in enumerate(load(DATA / lib / f"{side}_all.json")):
            p = r["probing input"]
            if not r["versions"] or not MIN_PREFIX <= len(p) <= MAX_PREFIX or p in seen or not r["function"].startswith(p):
                continue
            seen.add(p)
            mids = mapping_ids(lib, r)
            # U có thể thuộc nhiều mapping cùng replacement; đại diện bằng mapping đầu để mỗi hàm chỉ dùng một lần
            groups.setdefault(mids[0], []).append(dict(
                id=f"{lib}/{side}/{n}", lib=lib, side=side, mapping_id=mids[0], mapping_ids=mids,
                prefix=p, function=r["function"], reference=r["reference"], api_call=r["api_call"],
                alias=r["alias dict"], versions=r["versions"], func=func_key(r)))
        for mid in sorted(groups):
            rows = groups[mid]
            rng.shuffle(rows)
            picked, names = [], set()
            for r in rows:
                if len(picked) < per_mapping and r["func"] not in names:
                    picked.append(r)
                    names.add(r["func"])
            test += picked
            index += [r for r in rows if r["func"] not in names][:per_index]
    return test, index

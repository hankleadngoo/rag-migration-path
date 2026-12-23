"""Vị trí lời gọi: cắt hàm gốc ngay sau dấu chấm trước tên API, vd. `x = np.` | `product(shape)`."""
import random
import re

from common import mappings
from evaluation.api_match import CALL, blank_strings_and_comments, family_apis, find_calls


def leaf(api):
    name = api.split(".")[-1]
    return name + ("[" if name == "loc" else "(")


def add_site(row):
    """Thêm row['site'] (code tới sát tên API). Bỏ mẫu gọi bằng tên trần vì import nằm ngoài hàm."""
    fam = (row["lib"], mappings()[row["mapping_id"]]["seed"]["replacement_api"])
    deps, rep = family_apis(fam)
    rest = row["function"][len(row["prefix"]):]
    calls = [c for c in find_calls(rest, row["lib"], deps + [rep], row["alias"])
             if (c[0] == rep) == (row["side"] == "U")]
    if not calls:
        return None
    api, end, _ = calls[0]
    name = api.split(".")[-1]
    if not rest[:end].endswith("." + name):
        return None
    return dict(row, site=row["prefix"] + rest[:end - len(name)])


def control(row, rng):
    """Vị trí đối chứng trong cùng hàm: dòng kế tiếp không gọi API nào có trong KB."""
    names = [m["seed"][k] for m in mappings().values() if m["library"] == row["lib"]
             for k in ("deprecated_api", "replacement_api")]
    lines = row["prefix"].splitlines(keepends=True)
    ok = [i for i in range(2, len(lines)) if not re.match(r'\s*(def|class|@)', lines[i]) and CALL.search(blank_strings_and_comments(lines[i]))
          and not find_calls(lines[i], row["lib"], names, row["alias"])]
    if not ok:
        return None
    i = rng.choice(ok)
    return dict(row, prefix="".join(lines[:i]), site="".join(lines[:i]), truth=lines[i].strip())


def controls(rows, seed=0):
    rng = random.Random(seed)
    return [c for c in (control(r, rng) for r in rows) if c]

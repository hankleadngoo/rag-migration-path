"""Phát hiện lời gọi chép nguyên chữ ký trong ghi chú KB thay vì điền tham số thật."""
import re
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RESULTS  # noqa: E402
from evaluation.report import ci, mean, pct, read  # noqa: E402
from kb.store import strip_annotations  # noqa: E402
from kb.timeline import snapshots  # noqa: E402

TRUTH = snapshots()[-1][0]


@lru_cache(None)
def items(mapping, version, api):
    """Các mục `tên=mặc định`, `*args`, `**kwargs` trong mọi chữ ký của API ở phiên bản đó."""
    st, out = TRUTH.state(mapping, version) or {}, set()
    for sig in st.get(api, {}).get("signatures", []):
        body = re.sub(r"\s+", "", strip_annotations(sig))
        body = body[body.index("(") + 1: -1]
        out |= {x for x in re.split(r",(?![^(\[]*[)\]])", body) if "=" in x or x.startswith("*") and len(x) > 1}
    return frozenset(out)


def copied(r):
    """Chép chữ ký: có self/cls hay giá trị nội bộ (_NoValue) trong lời gọi, hoặc từ 2 mục trùng chữ ký ở phiên bản đích."""
    text = re.sub(r"\s+", "", r["gen"])
    if r["api"] is None:
        return False
    call = text[text.find(r["api"].split(".")[-1] + "("):]
    if re.search(r"\((?:self|cls)[,)]|_NoValue|no_default", call):
        return True
    # Bản @overload ghi mặc định là `...`; model thường điền None/True/False vào chỗ đó.
    pat = lambda x: re.escape(x[:-3]) + r"(?:None|True|False|\.\.\.)" if x.endswith("=...") else re.escape(x)
    same = sum(bool(re.search(r"(?<![\w*])" + pat(x) + r"(?=[,)]|$)", call)) for x in items(r["mapping"], r["version"], r["api"]))
    return same >= 2


def strict(r):
    return float(r["outcome"] == "correct" and r["args_ok"] is not False and not copied(r))


if __name__ == "__main__":
    good = lambda r: float(r["outcome"] == "correct" and r["args_ok"] is not False)
    for m in ("deepseek-1.3b", "qwen-1.5b"):
        gen, e2e = read(RESULTS / m / "generation.jsonl"), read(RESULTS / m / "end2end.jsonl")
        base = [r for r in gen if r["cond"] == "pin" and r["gold"] != "both"]
        before = {(r["id"], r["j"]): r["outcome"] for r in base}
        for src, conds in ((gen, ("pin", "flat", "path_raw", "path")), (e2e, ("doc1", "knn1", "knn3", "draft"))):
            for c in conds:
                z = [r for r in src if r["cond"] == c and r["gold"] != "both"]
                hit = [r for r in z if good(r)]
                wrong = [strict(r) for r in z if before[r["id"], r["j"]] in ("outdated", "premature")]
                right = [1 - strict(r) for r in z if before[r["id"], r["j"]] == "correct"]
                g = {k: pct(mean(strict(r) for r in z if r["gold"] == k)) for k in ("replacement", "deprecated")}
                lib = {k: pct(mean(strict(r) for r in z if r["lib"] == k)) for k in ("numpy", "pandas")}
                both = pct(mean(strict(r) for r in src if r["cond"] == c and r["gold"] == "both"))
                print(m, c, "cũ", pct(mean(map(good, z))), "chép", pct(mean(copied(r) for r in hit)),
                      "| chặt", pct(mean(map(strict, z))), [round(100 * x, 1) for x in ci(base, z, strict)], g, lib, "both", both,
                      "sửa", pct(mean(wrong)), "hỏng", pct(mean(right)))
        ex = [r["gen"].strip()[:80] for r in gen if r["cond"] == "path" and r["gold"] != "both" and good(r) and copied(r)]
        ok = [r["gen"].strip()[:70] for r in gen if r["cond"] == "path" and r["gold"] != "both" and good(r) and not copied(r)]
        print("  chép:", ex[::max(1, len(ex) // 8)][:8])
        print("  không chép:", ok[::max(1, len(ok) // 25)][:25])

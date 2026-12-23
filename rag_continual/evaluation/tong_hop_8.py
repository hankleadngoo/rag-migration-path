"""Gộp kết quả Kaggle của 8 thư viện thành thu_nghiem/TONG_HOP_8_THU_VIEN.md.

  python -X utf8 evaluation/tong_hop_8.py
  python -X utf8 evaluation/tong_hop_8.py --kq thu_nghiem --out thu_nghiem/TONG_HOP_8_THU_VIEN.md

Đọc:
  <kq>/ket_qua_rag/<model>/generation.jsonl   numpy + pandas (notebook rag_kaggle.ipynb)
  <kq>/ket_qua_m1m2/m1m2/<model>/<lib>.jsonl  6 thư viện còn lại (notebook rag_m1m2.ipynb)

Bỏ các lượt "khoá module": đề cắt ngay trước tên hàm nên đã viết sẵn module (vd. `scipy.misc.`),
trong khi API cần dùng nằm ở module khác (`scipy.special.comb`). Model không thể viết đúng ở các lượt này.
"""
import argparse
import collections
import json
import os
import re
import sys
from pathlib import Path

os.environ["RAG_LIBS"] = "all"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ALL_LIBS, ROOT, mappings  # noqa: E402
from evaluation.api_match import root_aliases  # noqa: E402
from evaluation.copied import copied  # noqa: E402
from evaluation.report import ci, mean  # noqa: E402
from retrieval.data import split  # noqa: E402
from retrieval.sites import add_site  # noqa: E402

NAMES = {"deepseek-1.3b": "DeepSeek-Coder-1.3B", "qwen-1.5b": "Qwen2.5-Coder-1.5B"}
TOP = {"numpy": "numpy", "pandas": "pandas", "pytorch": "torch", "scikit-learn": "sklearn", "scipy": "scipy",
       "seaborn": "seaborn", "tensorflow": "tensorflow", "transformers": "transformers"}
# Kiểm tra riêng (sinh lại 120 mẫu trên máy cá nhân, so từng chữ với bản Kaggle), không do script này tính.
NOTE = ("Qwen trên Kaggle cho kết quả khác máy cá nhân (khớp 72/120 mẫu, cả fp16 lẫn fp32), chưa rõ nguyên nhân. "
        "DeepSeek khớp 117/120.")


def load(kq, model):
    out, seen = [], set()
    for r in map(json.loads, open(kq / "ket_qua_rag" / model / "generation.jsonl", encoding="utf8")):
        if r["cond"] not in ("pin", "path"):
            continue
        k = (r["id"], r["version"], r["cond"])
        if k in seen:  # numpy 1.20.0 xuất hiện ở hai mốc: chỉ tính một lần
            continue
        seen.add(k)
        r["copied"] = copied(r)
        r["m1"] = r["outcome"] == "correct" and r["args_ok"] is not False and not r["copied"]
        r["m2"] = r["outcome"] == "outdated"
        out.append(r)
    for f in sorted((kq / "ket_qua_m1m2" / "m1m2" / model).glob("*.jsonl")):
        out += map(json.loads, open(f, encoding="utf8"))
    for r in out:
        r["j"] = r["version"]  # ghép cặp chưa áp dụng / áp dụng theo (mẫu, phiên bản)
    return [r for r in out if r["gold"] in ("replacement", "deprecated")]


def module_in_prompt(r, rows):
    """Module đã viết sẵn ở cuối đề, vd. `scipy.misc.` -> scipy.misc; None nếu là phương thức của một biến."""
    row = rows[r["id"]]
    m = re.search(r"([A-Za-z_][\w.]*)\.$", row["site"].splitlines()[-1])
    if not m:
        return None
    parts, al = m.group(1).split("."), root_aliases(r["lib"], row["alias"])
    if row["alias"] and parts[0] in row["alias"]:
        parts = row["alias"][parts[0]].split(".") + parts[1:]
    elif parts[0] in al:
        parts = al[parts[0]].split(".") + parts[1:]
    full = ".".join(parts)
    return full if full.split(".")[0] == TOP[r["lib"]] else None


def locked(r, rows):
    seed = mappings()[r["mapping"]]["seed"]
    need = seed["replacement_api"] if r["gold"] == "replacement" else seed["deprecated_api"]
    mod = module_in_prompt(r, rows)
    return mod is not None and not need.startswith(mod + ".")


def kind(r):
    if r["outcome"] == "correct":
        return "M1" if r["m1"] else "đúng API, sai tham số/chép"
    return {"outdated": "M2 lỗi thời", "premature": "chưa tồn tại", "none": "không gọi API đích"}[r["outcome"]]


def stats(R):
    a = [r for r in R if r["cond"] == "pin"]
    b = [r for r in R if r["cond"] == "path"]
    oa, ob = [r for r in a if r["gold"] == "deprecated"], [r for r in b if r["gold"] == "deprecated"]
    return dict(n=len(a), p=mean(r["m1"] for r in a), q=mean(r["m1"] for r in b), d=ci(a, b, lambda r: float(r["m1"])),
                m2a=sum(r["m2"] for r in a), m2b=sum(r["m2"] for r in b),
                on=len(oa), oa=mean(r["m1"] for r in oa), ob=mean(r["m1"] for r in ob))


def vn(n):
    return f"{n:,}".replace(",", ".")


def line(lib, x):
    d, n = x["d"], x["n"]
    old = "–" if not x["on"] else f"{100 * x['oa']:.1f} → {100 * x['ob']:.1f} (n={x['on']})"
    return (f"| {lib} | {n} | {100 * x['p']:.1f} | **{100 * x['q']:.1f}** | {100 * d[0]:+.1f} [{100 * d[1]:+.1f}; {100 * d[2]:+.1f}] "
            f"| {x['m2a']} ({100 * x['m2a'] / n:.1f}%) | {x['m2b']} ({100 * x['m2b'] / n:.1f}%) | {old} |")


HEAD = ("| Thư viện | Lượt | M1 chưa áp dụng | M1 áp dụng | Chênh lệch [CI 95%] | M2 chưa áp dụng | M2 áp dụng "
        "| Cần API cũ: M1 trước → sau |\n|---|---|---|---|---|---|---|---|")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kq", default=str(ROOT / "thu_nghiem"), help="thư mục chứa ket_qua_rag/ và ket_qua_m1m2/")
    ap.add_argument("--out", default=str(ROOT / "thu_nghiem" / "TONG_HOP_8_THU_VIEN.md"))
    a = ap.parse_args()
    kq = Path(a.kq)
    rows = {r["id"]: r for r in map(add_site, split(15, 150)[0]) if r}  # đúng tập mẫu run_m1m2.py dùng
    D = {m: load(kq, m) for m in NAMES}
    for R in D.values():
        for r in R:
            r["locked"] = locked(r, rows)

    base = [r for r in D["deepseek-1.3b"] if r["cond"] == "pin"]
    n_lock = collections.Counter(r["lib"] for r in base if r["locked"])
    tot = sum(n_lock.values())
    print("Lượt bị khoá module:", {lib: f"{n_lock[lib]}/{sum(r['lib'] == lib for r in base)}" for lib in ALL_LIBS})

    md = ["# M1, M2 trên 8 thư viện (lần chạy Kaggle)", "",
          f"Đã bỏ {vn(tot)} lượt ({100 * tot / len(base):.0f}%) mà đề cắt sẵn module cũ hoặc mới, khiến model không thể viết đúng API cần dùng",
          "(" + ", ".join(f"{lib} {vn(n_lock[lib])}" for lib in ALL_LIBS if n_lock[lib]) + "). "
          "numpy và pandas tính lại từ bản ghi đợt trước, mỗi phiên bản một lần.",
          "Ghi chú RAG được đưa đúng chunk (mức trần, chưa tính lỗi truy hồi). M1 (%): đúng API và tham số. M2: số lượt gọi API lỗi thời."]
    raw = []
    for m, R in D.items():
        keep = [r for r in R if not r["locked"]]
        md += ["", f"## {NAMES[m]}", "", HEAD]
        for lib in ALL_LIBS:
            md.append(line(lib, stats([r for r in keep if r["lib"] == lib])))
        md.append(line("**TẤT CẢ**", stats(keep)))
        x = stats(R)
        raw.append(f"| {NAMES[m]} | {x['n']} | {100 * x['p']:.1f} | {100 * x['q']:.1f} | {x['m2a']} | {x['m2b']} |")
        print(f"\n{NAMES[m]}, phân bố kết quả khi áp dụng (%), đã bỏ lượt khoá module:")
        for lib in ALL_LIBS:
            b = [r for r in keep if r["lib"] == lib and r["cond"] == "path"]
            c = collections.Counter(map(kind, b))
            print(f"  {lib:13}", {k: round(100 * v / len(b), 1) for k, v in sorted(c.items())})
    md += ["", NOTE, "", "## Tính cả các lượt bị khoá module", "",
           "| Model | Lượt | M1 chưa áp dụng | M1 áp dụng | M2 chưa áp dụng | M2 áp dụng |", "|---|---|---|---|---|---|", *raw]
    Path(a.out).write_text("\n".join(md) + "\n", "utf8")
    print("\nĐã ghi", a.out)

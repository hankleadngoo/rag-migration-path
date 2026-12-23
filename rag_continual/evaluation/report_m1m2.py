"""Tổng hợp M1, M2 từ <kết quả>/m1m2/<model>/<thư viện>.jsonl.

  python -X utf8 evaluation/report_m1m2.py
Ghi vào <kết quả>/m1m2/:
  KET_QUA_M1_M2.md   bảng so sánh chưa áp dụng và áp dụng, theo thư viện và theo nhóm
  tong_hop.csv       một dòng cho mỗi model × thư viện
  theo_cap_api.csv   một dòng cho mỗi model × cặp API
  theo_chunk.csv     một dòng cho mỗi model × chunk (cặp API ở một mốc phiên bản)
  code_<model>.csv   từng đoạn code trước và sau khi áp dụng (mở bằng Excel)
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RESULTS  # noqa: E402
from evaluation.report import ci, mean  # noqa: E402

D = RESULTS / "m1m2"
TITLES = {"deepseek-1.3b": "DeepSeek-Coder-1.3B", "qwen-1.5b": "Qwen2.5-Coder-1.5B"}
COUNTED = ("replacement", "deprecated")  # lượt mà đúng một trong hai API là lựa chọn đúng


def load(model):
    recs = []
    for f in sorted((D / model).glob("*.jsonl")):
        recs += [json.loads(x) for x in f.read_text("utf8").splitlines()]
    return [r for r in recs if r["gold"] in COUNTED]


def stats(recs):
    """M1 và M2 của hai cấu hình trên cùng các lượt."""
    a, b = ([r for r in recs if r["cond"] == c] for c in ("pin", "path"))
    if not a:
        return None
    m1 = lambda r: float(r["m1"])
    chunks = {}
    for r in b:
        chunks.setdefault((r["mapping"], r["chunk"]), []).append(r["m1"])
    return dict(n=len(a), samples=len({r["id"] for r in a}), m1_pin=mean(map(m1, a)), m1_path=mean(map(m1, b)), diff=ci(a, b, m1),
                m2_pin=sum(r["m2"] for r in a), m2_path=sum(r["m2"] for r in b), chunks=len(chunks),
                chunk_m1=mean(mean(v) for v in chunks.values()))


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}"


def row_md(label, s):
    return (f"| {label} | {s['samples']} | {s['n']} | {pct(s['m1_pin'])} | **{pct(s['m1_path'])}** | "
            f"{100 * s['diff'][0]:+.1f} [{100 * s['diff'][1]:+.1f}; {100 * s['diff'][2]:+.1f}] | "
            f"{s['m2_pin']} ({pct(s['m2_pin'] / s['n'])}) | {s['m2_path']} ({pct(s['m2_path'] / s['n'])}) | {s['chunks']} | {pct(s['chunk_m1'])} |")


HEAD = ("| {0} | Mẫu code | Lượt | M1 chưa áp dụng | M1 áp dụng | Chênh lệch M1 [CI 95%] | M2 chưa áp dụng: số (%) "
        "| M2 áp dụng: số (%) | Chunk được dùng | M1 trung bình theo chunk |\n|---|---|---|---|---|---|---|---|---|---|")


def main():
    models = [m for m in TITLES if (D / m).is_dir()] + [p.name for p in D.iterdir() if p.is_dir() and p.name not in TITLES]
    md = ["# M1 và M2 của RAG theo migration path\n",
          "**Chưa áp dụng:** model chỉ được cho biết phiên bản thư viện. "
          "**Áp dụng:** thêm một dòng ghi chú lấy từ chunk migration path đúng với phiên bản đó, đặt sát dòng đang viết.\n",
          "- **M1, đúng API + tham số (%):** gọi đúng API của phiên bản, tham số không trái chữ ký, không chép nguyên chữ ký từ ghi chú. Cao là tốt.",
          "- **M2, gọi API lỗi thời:** số lượt (và %) gọi API đã deprecated hoặc bị gỡ ở phiên bản đó. Thấp là tốt.",
          "- **Lượt:** một mẫu code ở một phiên bản, chỉ tính khi đúng một trong hai API là lựa chọn đúng.",
          "- **Chunk:** một cặp API ở một mốc phiên bản. M1 trung bình theo chunk = trung bình M1 (áp dụng) của từng chunk được dùng.",
          "- **CI 95%:** bootstrap 2.000 lần theo mẫu code. Ghi chú được đưa đúng (mức trần, chưa tính lỗi truy hồi).\n"]
    total, by_pair, by_chunk = [], [], []
    for m in models:
        recs = load(m)
        if not recs:
            continue
        libs = sorted({r["lib"] for r in recs})
        md += [f"## {TITLES.get(m, m)}\n", HEAD.format("Thư viện")]
        for lib in libs:
            s = stats([r for r in recs if r["lib"] == lib])
            md.append(row_md(lib, s))
            total.append(dict(model=m, lib=lib, **{k: v for k, v in s.items() if k != "diff"},
                              diff=s["diff"][0], ci_low=s["diff"][1], ci_high=s["diff"][2]))
        md.append(row_md("**Tất cả**", stats(recs)) + "\n")
        md += [HEAD.format("Nhóm")]
        for label, f in (("Cần API mới", lambda r: r["gold"] == "replacement"), ("Cần API cũ", lambda r: r["gold"] == "deprecated")):
            s = stats([r for r in recs if f(r)])
            if s:
                md.append(row_md(label, s))
        md.append("")
        for key, store, fields in (("pair", by_pair, ("lib", "pair")), (None, by_chunk, ("lib", "pair", "chunk"))):
            groups = {}
            for r in recs:
                groups.setdefault(tuple(r[k] for k in fields), []).append(r)
            for k, v in sorted(groups.items()):
                s = stats(v)
                store.append(dict(model=m, **dict(zip(fields, k)), n=s["n"], m1_pin=round(100 * s["m1_pin"], 1), m1_path=round(100 * s["m1_path"], 1),
                                  m2_pin=s["m2_pin"], m2_path=s["m2_path"]))
        write_code(m, recs)
    md.append("Chi tiết theo cặp API: `theo_cap_api.csv`. Theo chunk: `theo_chunk.csv`. Code trước và sau: `code_<model>.csv`.")
    (D / "KET_QUA_M1_M2.md").write_text("\n".join(md) + "\n", "utf8")
    for name, rows in (("tong_hop.csv", total), ("theo_cap_api.csv", by_pair), ("theo_chunk.csv", by_chunk)):
        if rows:
            with (D / name).open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, list(rows[0]))
                w.writeheader()
                w.writerows([{k: (round(100 * v, 1) if k in ("m1_pin", "m1_path", "chunk_m1", "diff", "ci_low", "ci_high") and name == "tong_hop.csv" else v)
                              for k, v in r.items()} for r in rows])
    print((D / "KET_QUA_M1_M2.md").read_text("utf8"))


def verdict(r):
    if r["outcome"] != "correct":
        return {"outdated": "sai: API lỗi thời", "premature": "sai: API chưa tồn tại", "none": "không gọi API đích"}[r["outcome"]]
    return "đúng API nhưng chép nguyên chữ ký" if r["copied"] else "đúng API nhưng sai tham số" if r["args_ok"] is False else "đúng API + tham số"


def write_code(model, recs):
    samples = {}
    for f in D.glob("mau_*.json"):
        samples.update(json.loads(f.read_text("utf8")))
    after = {(r["id"], r["version"]): r for r in recs if r["cond"] == "path"}
    with (D / f"code_{model}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Thư viện", "Mẫu", "Phiên bản", "Cặp API", "API cần dùng", "Chunk", "Code phía trước", "Dòng gốc trong repo",
                    "CODE CHƯA ÁP DỤNG", "Đánh giá chưa áp dụng", "Ghi chú từ KB", "CODE ÁP DỤNG", "Đánh giá áp dụng"])
        for a in (r for r in recs if r["cond"] == "pin"):
            b, s = after[a["id"], a["version"]], samples.get(a["id"], {})
            need = a["pair"].split(" -> ")[1 if a["gold"] == "replacement" else 0]
            w.writerow([a["lib"], a["id"], a["version"], a["pair"], need, b["chunk"], s.get("context", ""), s.get("original", ""),
                        s.get("lead", "") + a["gen"].rstrip(), verdict(a), b["note"], s.get("lead", "") + b["gen"].rstrip(), verdict(b)])


if __name__ == "__main__":
    main()

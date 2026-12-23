"""Xuất kết quả để đối chiếu bằng mắt: python -X utf8 evaluation/export_code.py

Ghi vào <thư mục kết quả>/so_sanh/:
  metrics.csv        mọi metric theo model và theo nhóm, không áp dụng và có áp dụng
  code_<model>.csv   từng đoạn code sinh ra trước và sau khi áp dụng (mở bằng Excel)
  code_<model>.html  cùng nội dung, hai bên cạnh nhau, có bộ lọc (mở bằng trình duyệt)
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RESULTS, mappings  # noqa: E402
from evaluation.compare import MODELS, changed, continual, good, wrong  # noqa: E402
from evaluation.copied import copied  # noqa: E402
from evaluation.report import at, ci, mean, read  # noqa: E402
from generation.generate import one_line  # noqa: E402
from kb.timeline import snapshots  # noqa: E402
from retrieval.data import split  # noqa: E402
from retrieval.index import KnnIndex  # noqa: E402
from retrieval.sites import add_site  # noqa: E402
from run_experiment import LAST, PER_INDEX, PER_MAPPING, cards_for, invalid_in_draft  # noqa: E402

OUT = RESULTS / "so_sanh"
CONTEXT = 12  # số dòng code phía trước được hiển thị; model được đọc nhiều hơn (tới 800 token)
WAYS = {"path": "đưa sẵn đúng ghi chú", "knn3": "tự tìm ghi chú: code tương tự top-3", "draft": "tự tìm ghi chú: viết nháp rồi sửa"}


def verdict(r):
    if r["outcome"] != "correct":
        return {"outdated": "sai: API lỗi thời", "premature": "sai: API chưa tồn tại", "none": "không gọi API đích"}[r["outcome"]]
    if copied(r):
        return "đúng API nhưng chép nguyên chữ ký"
    return "đúng API nhưng sai tham số" if r["args_ok"] is False else "đúng API + tham số"


def change(a, b):
    return {(0, 1): "chưa đúng → đúng", (1, 0): "đúng → chưa đúng", (1, 1): "đúng cả hai", (0, 0): "chưa đúng cả hai"}[int(good(a)), int(good(b))]


def pair(mid):
    s = mappings()[mid]["seed"]
    return f"{s['deprecated_api']} → {s['replacement_api']}"


def code_rows(name, samples, knn, kb):
    """Mỗi phần tử là một lượt: một mẫu code ở một phiên bản thư viện."""
    recs = read(RESULTS / name / "generation.jsonl") + read(RESULTS / name / "end2end.jsonl")
    got = {(r["cond"], r["id"], r["j"]): r for r in recs}
    for (cond, i, j), a in got.items():
        if cond != "pin":
            continue
        r, s, v = samples[i], mappings()[a["mapping"]]["seed"], a["version"]
        notes = lambda mids: "\n".join("# " + ln for c in cards_for("path", {LAST: (kb, None)}, LAST, mids, v) for ln in c)
        mids = {"path": [a["mapping"]], "knn3": knn[i][:3], "draft": invalid_in_draft(kb, a["gen"], r, v)[:3]}
        lead = r["site"][r["site"].rfind("\n") + 1:]
        yield dict(id=i, lib=a["lib"], version=v, pair=pair(a["mapping"]), counted=a["gold"] != "both",
                   need={"replacement": s["replacement_api"], "deprecated": s["deprecated_api"], "both": "cả hai đều hợp lệ"}[a["gold"]],
                   before=lead + a["gen"].rstrip(), before_ok=verdict(a),
                   after={w: dict(note=notes(mids[w]), code=lead + got[w, i, j]["gen"].rstrip(),
                                  ok=verdict(got[w, i, j]), change=change(a, got[w, i, j])) for w in WAYS})


def write_code(name, title, samples, knn, kb):
    rows = list(code_rows(name, samples, knn, kb))
    shown = {}
    for i, r in samples.items():
        lines = r["site"].splitlines()
        shown[i] = dict(context="\n".join(lines[:-1][-CONTEXT:]),
                        original=lines[-1] + one_line(r["function"][len(r["site"]):]).rstrip())
    head = ["Mẫu", "Thư viện", "Phiên bản", "Cặp API", "API cần dùng", "Tính vào metric", "Code phía trước", "Dòng gốc trong repo",
            "CODE KHÔNG ÁP DỤNG", "Đánh giá không áp dụng", "Ghi chú từ KB", "CODE CÓ ÁP DỤNG", "Đánh giá có áp dụng", "Thay đổi"]
    for w in ("knn3", "draft"):
        head += [f"Code ({WAYS[w]})", f"Đánh giá ({WAYS[w]})"]
    with (OUT / f"code_{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:  # BOM để Excel đọc đúng tiếng Việt
        w = csv.writer(f)
        w.writerow(head)
        for r in rows:
            p, s = r["after"]["path"], shown[r["id"]]
            w.writerow([r["id"], r["lib"], r["version"], r["pair"], r["need"], "có" if r["counted"] else "không", s["context"], s["original"],
                        r["before"], r["before_ok"], p["note"], p["code"], p["ok"], p["change"],
                        *(r["after"][k][x] for k in ("knn3", "draft") for x in ("code", "ok"))])
    data = json.dumps(dict(title=title, ways=WAYS, samples=shown, rows=rows), ensure_ascii=False).replace("</", "<\\/")
    page = (Path(__file__).parent / "compare_page.html").read_text("utf8")
    (OUT / f"code_{name}.html").write_text(page.replace("__TITLE__", title).replace("__DATA__", data), "utf8")
    return rows


def metric_rows(name, title):
    d = RESULTS / name
    gen, e2e, pref = read(d / "generation.jsonl"), read(d / "end2end.jsonl"), read(d / "preference.jsonl")
    loc = read(d / "locality.jsonl")
    ways = ("pin", "flat", "path", "doc1", "knn1", "knn3", "draft")
    z = {c: [r for r in gen + e2e if r["cond"] == c and r["gold"] != "both"] for c in ways}
    groups = {"tất cả": lambda r: True, "numpy": lambda r: r["lib"] == "numpy", "pandas": lambda r: r["lib"] == "pandas",
              "cần API mới": lambda r: r["gold"] == "replacement", "cần API cũ": lambda r: r["gold"] == "deprecated",
              "bỏ 3 cặp → loc": lambda r: not mappings()[r["mapping"]]["seed"]["replacement_api"].endswith(".loc"),
              **{pair(m): (lambda r, m=m: r["mapping"] == m) for m in sorted({r["mapping"] for r in gen})}}
    num = lambda x: "" if x is None else round(100 * x, 1)

    def line(metric, group, n, val, diff=None):
        return [title, metric, group, n, *(num(val.get(c)) for c in ways), *(map(num, diff) if diff else ("", "", ""))]

    out = []
    for label, f, src in (("M1 Đúng API + tham số (cao hơn tốt hơn)", good, z),
                          ("M2 Gọi API lỗi thời (thấp hơn tốt hơn)", lambda r: float(r["outcome"] == "outdated"), z),
                          ("M3 Gọi API chưa tồn tại (thấp hơn tốt hơn)", lambda r: float(r["outcome"] == "premature"), z),
                          ("M4 Không gọi API đích (thấp hơn tốt hơn)", lambda r: float(r["outcome"] == "none"), z),
                          ("M5 Xác suất nghiêng về API đúng (cao hơn tốt hơn)", lambda r: float(r["ok"]), {c: at(pref, c) for c in ways[:3]})):
        for g, keep in groups.items():
            s = {c: list(filter(keep, v)) for c, v in src.items()}
            if s["pin"]:
                out.append(line(label, g, len(s["pin"]), {c: mean(map(f, v)) for c, v in s.items()}, ci(s["pin"], s["path"], f)))
    ch = {c: changed(z["pin"], z[c]) for c in ways[1:]}
    out.append(line("M6 Sửa được ca vốn sai (cao hơn tốt hơn)", "tất cả", ch["path"][2], {c: x[0] for c, x in ch.items()}))
    out.append(line("M7 Làm hỏng ca vốn đúng (thấp hơn tốt hơn)", "tất cả", ch["path"][3], {c: x[1] for c, x in ch.items()}))
    cl, n = continual(pref), len(at(pref, "pin"))
    out.append(line("M8 ACC trung bình cuối (cao hơn tốt hơn)", "tất cả", n, {c: x[0] for c, x in cl.items()}))
    out.append(line("M9 BWT (âm = quên)", "tất cả", n, {c: x[1] for c, x in cl.items()}))
    lc = {c: [r["changed"] for r in loc if r["cond"] == c] for c in ("pin", "knn1", "knn3", "draft")}
    out.append(line("M10 Đổi dòng không liên quan (thấp hơn tốt hơn)", "tất cả", len(lc["pin"]), {c: mean(v) for c, v in lc.items()}))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    kb = snapshots()[-1][0]
    test, index = split(PER_MAPPING, PER_INDEX)
    rows = [r for r in map(add_site, test) if r]
    samples, knn = {r["id"]: r for r in rows}, dict(zip([r["id"] for r in rows], KnnIndex(index).rank(rows)))
    metrics = []
    for name, title in MODELS.items():
        if not (RESULTS / name / "locality.jsonl").exists():
            print(f"bỏ qua {name}: chưa chạy xong run_experiment.py")
            continue
        done = [r for r in write_code(name, title, samples, knn, kb) if r["counted"]]
        metrics += metric_rows(name, title)
        n = {k: sum(r["after"]["path"]["change"] == k for r in done) for k in
             ("chưa đúng → đúng", "đúng → chưa đúng", "đúng cả hai", "chưa đúng cả hai")}
        print(f"{title}: {len(done)} lượt; " + "; ".join(f"{k}: {v}" for k, v in n.items()))
    with (OUT / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Metric (%)", "Nhóm", "Số lượt", "KHÔNG ÁP DỤNG", "RAG phẳng", "CÓ ÁP DỤNG (đưa sẵn đúng ghi chú)", "Tự tìm: tài liệu top-1",
                    "Tự tìm: code tương tự top-1", "Tự tìm: code tương tự top-3", "Tự tìm: viết nháp rồi sửa",
                    "Chênh lệch có − không", "CI95 dưới", "CI95 trên"])
        w.writerows(metrics)
    print("Đã ghi", OUT)


if __name__ == "__main__":
    main()

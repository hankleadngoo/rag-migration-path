"""Tổng hợp results/<model>/*.jsonl -> results/<model>/summary.json và in bảng Markdown."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RESULTS, dump, load, mappings  # noqa: E402
from kb.timeline import CUTOFFS  # noqa: E402

LAST = len(CUTOFFS) - 1
KB = ("flat", "path_raw", "path")


def read(p):
    return [json.loads(x) for x in p.read_text("utf8").splitlines()]


def mean(xs):
    xs = list(xs)
    return float(np.mean(xs)) if xs else None


def ci(recs_a, recs_b, f, n=2000):
    """Chênh lệch trung bình b - a và khoảng tin cậy 95%, bootstrap theo mẫu code (một mẫu góp nhiều phiên bản)."""
    a = {(r["id"], r["j"]): f(r) for r in recs_a}
    d = {}
    for r in recs_b:
        if (r["id"], r["j"]) in a:
            d.setdefault(r["id"], []).append(f(r) - a[r["id"], r["j"]])
    tot, cnt = np.array([sum(v) for v in d.values()]), np.array([len(v) for v in d.values()])
    idx = np.random.default_rng(0).integers(0, len(tot), (n, len(tot)))
    boot = tot[idx].sum(1) / cnt[idx].sum(1)
    return [float(tot.sum() / cnt.sum()), *map(float, np.percentile(boot, [2.5, 97.5]))]


def pct(x):
    return "–" if x is None else f"{100*x:.1f}"


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
    print()


def at(recs, cond, t=LAST):
    return [r for r in recs if r["cond"] == cond and r["t"] == t]


def main(name):
    d, S = RESULTS / name, {}
    pref, gen, e2e, loc = (read(d / f"{f}.jsonl") for f in ("preference", "generation", "end2end", "locality"))
    ok = lambda r: float(r["ok"])
    print(f"\n# {name}\n\n## E1. Ưu tiên đúng API theo phiên bản (KB bước cuối, %)\n")
    rows, S["preference"] = [], {}
    for c in ("none", "pin") + KB:
        z = at(pref, c)
        s = S["preference"][c] = {
            "all": mean(map(ok, z)),
            **{g: mean(ok(r) for r in z if r["gold"] == g) for g in ("replacement", "deprecated")},
            **{lib: mean(ok(r) for r in z if r["lib"] == lib) for lib in ("numpy", "pandas")},
            "n": len(z), "vs_pin": ci(at(pref, "pin"), z, ok)}
        rows.append([c, *(pct(s[k]) for k in ("all", "replacement", "deprecated", "numpy", "pandas")),
                     "{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * x for x in s["vs_pin"]))])
    n = {g: sum(r["gold"] == g for r in at(pref, "pin")) for g in ("replacement", "deprecated")}
    table(["điều kiện", "tất cả", f"cần API mới (n={n['replacement']})", f"cần API cũ (n={n['deprecated']})",
           "numpy", "pandas", "so với pin [CI95]"], rows)

    print("## Ma trận continual R[t][j] (E1, %): hàng = KB sau bước t, cột = môi trường của bước j\n")
    S["continual"] = {}
    for c in KB:
        R = [[mean(ok(r) for r in pref if r["cond"] == c and r["t"] == t and r["j"] == j) if j <= t else None
              for j in range(LAST + 1)] for t in range(LAST + 1)]
        bwt = mean(R[LAST][j] - R[j][j] for j in range(LAST))
        S["continual"][c] = {"R": R, "final_acc": mean(R[LAST]), "bwt": bwt}
        print(f"**{c}**: ACC cuối {pct(mean(R[LAST]))}, BWT {100*bwt:+.1f}\n")
        table(["t \\ j"] + [x[:4] for x in CUTOFFS], [[CUTOFFS[t][:4]] + [pct(x) for x in R[t]] for t in range(LAST + 1)])
    c0 = [mean(ok(r) for r in pref if r["cond"] == "pin" and r["j"] == j) for j in range(LAST + 1)]
    S["continual"]["pin"] = {"by_step": c0, "final_acc": mean(c0)}
    print(f"pin (model đóng băng) theo j: {[pct(x) for x in c0]}; trung bình {pct(mean(c0))}; "
          f"n theo j: {[sum(r['cond'] == 'pin' and r['j'] == j for r in pref) for j in range(LAST + 1)]}\n")

    def gen_table(title, recs, conds, key):
        print(f"## {title}\n")
        S[key], rows = {}, []
        base = [r for r in gen if r["cond"] == "pin" and r["gold"] != "both"]
        before = {(r["id"], r["j"]): r["outcome"] for r in base}
        for c in conds:
            z = [r for r in (recs if c != "pin" else gen) if r["cond"] == c and r["t"] == LAST]
            h = [r for r in z if r["gold"] != "both"]
            good = lambda r: float(r["outcome"] == "correct" and r["args_ok"] is not False)
            s = S[key][c] = {o: mean(r["outcome"] == o for r in h) for o in ("correct", "outdated", "premature", "none")}
            hit = [r for r in h if r["outcome"] != "none"]
            s.update(correct_args=mean(map(good, h)), correct_given_call=mean(r["outcome"] == "correct" for r in hit),
                     both_correct=mean(r["outcome"] == "correct" for r in z if r["gold"] == "both"), n=len(h),
                     backward_correct=mean(r["outcome"] == "correct" for r in h if r["gold"] == "deprecated"),
                     vs_pin=ci(base, h, good))
            was = lambda *o: [r["outcome"] == "correct" for r in h if before[r["id"], r["j"]] in o]
            s["fixed"], s["n_wrong"] = mean(was("outdated", "premature")), len(was("outdated", "premature"))
            s["broken"], s["n_right"] = 1 - mean(was("correct")), len(was("correct"))
            if c == "draft":
                s["regenerated"] = mean(r["regenerated"] for r in z)
            rows.append([c, *(pct(s[k]) for k in ("correct", "correct_args", "outdated", "premature", "none",
                                                  "fixed", "broken", "backward_correct", "both_correct")),
                         "{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * x for x in s["vs_pin"]))])
        table(["điều kiện", "đúng API", "đúng API + tham số", "API lỗi thời", "API chưa tồn tại", "không gọi",
               "sửa được ca pin sai", "làm hỏng ca pin đúng", "đúng khi cần API cũ", "đúng khi cả hai hợp lệ", "đúng+tham số so với pin [CI95]"], rows)
        print(f"pin sai: {S[key]['pin']['n_wrong']} mẫu, pin đúng: {S[key]['pin']['n_right']} mẫu\n")

    gen_table("E2. Sinh code tại vị trí gọi, truy hồi lý tưởng (%)", gen, ("none", "pin") + KB, "generation")
    good = lambda r: float(r["outcome"] == "correct" and r["args_ok"] is not False)
    print("### Migration path so với KB phẳng (E2, đúng API + tham số, chênh lệch điểm % [CI95])\n")
    S["path_vs_flat"], rows = {}, []
    for label, f in (("cần API mới", lambda r: r["gold"] == "replacement"), ("cần API cũ", lambda r: r["gold"] == "deprecated"),
                     ("cả hai hợp lệ", lambda r: r["gold"] == "both")):
        a, b, p = ([r for r in gen if r["cond"] == c and f(r)] for c in ("flat", "path", "pin"))
        S["path_vs_flat"][label] = {"n": len(a), "pin": mean(map(good, p)), "flat": mean(map(good, a)),
                                    "path": mean(map(good, b)), "diff": ci(a, b, good)}
        x = S["path_vs_flat"][label]
        rows.append([label, x["n"], pct(x["pin"]), pct(x["flat"]), pct(x["path"]),
                     "{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * y for y in x["diff"]))])
    table(["nhóm", "n", "pin", "flat", "path", "path − flat"], rows)
    print("### Theo môi trường, KB đã ở bước cuối (E2, đúng API + tham số, %, chỉ tính mẫu có đúng một API hợp lệ)\n")
    S["by_env"] = {c: [mean(good(r) for r in gen if r["cond"] == c and r["j"] == j and r["gold"] != "both")
                       for j in range(LAST + 1)] for c in ("pin",) + KB}
    table(["điều kiện"] + [x[:4] for x in CUTOFFS], [[c] + [pct(x) for x in v] for c, v in S["by_env"].items()])
    print("### Theo cặp API (E2, đúng API + tham số, %)\n")
    S["by_api"], rows = {}, []
    for m in sorted({r["mapping"] for r in gen}):
        seed = mappings()[m]["seed"]
        name_ = seed["deprecated_api"].split(".", 1)[1] + " → " + seed["replacement_api"].split(".")[-1]
        S["by_api"][name_] = x = {c: mean(good(r) for r in gen if r["cond"] == c and r["mapping"] == m and r["gold"] != "both")
                                  for c in ("pin", "flat", "path")}
        rows.append([name_, *(pct(v) for v in x.values())])
    table(["cặp", "pin", "flat", "path"], rows)
    print("## Truy hồi: tỉ lệ tìm đúng họ API\n")
    S["retrieval"] = rec = load(d / "retrieval.json")
    table(["thư viện", "doc top1", "doc top3", "knn top1", "knn top3"],
          [[lib, *(pct(rec[lib][m][k]) for m in ("doc", "knn") for k in ("top1", "top3"))] for lib in rec])
    gen_table("E3. Đầu cuối, RAG tự truy hồi (%)", e2e, ("pin", "doc1", "knn1", "knn3", "draft"), "end2end")
    print(f"draft phải sinh lại: {pct(S['end2end']['draft']['regenerated'])}% số mẫu\n")
    print("## E4. Vị trí không liên quan tới KB (%)\n")
    S["locality"], rows = {}, []
    for c in ("pin", "knn1", "knn3", "draft"):
        z = [r for r in loc if r["cond"] == c]
        s = S["locality"][c] = {k: mean(r[k] for r in z) for k in ("exact", "changed", "kb_api")} | {"n": len(z)}
        s["comment"] = mean(r["next_line"].startswith("#") for r in z)
        rows.append([c, *(pct(s[k]) for k in ("exact", "changed", "kb_api", "comment"))])
    table(["điều kiện", "trùng dòng gốc", "dòng sinh ra bị đổi so với pin", "chèn API của KB sai chỗ", "chỉ viết comment"], rows)
    dump(S, d / "summary.json")


if __name__ == "__main__":
    for m in sys.argv[1:] or [p.name for p in sorted(RESULTS.iterdir()) if (p / "locality.jsonl").exists()]:
        main(m)

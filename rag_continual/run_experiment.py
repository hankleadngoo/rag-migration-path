"""Chạy toàn bộ so sánh cho một model và ghi bản ghi thô vào results/<model>/.

  python -X utf8 run_experiment.py deepseek-1.3b

E1 preference  P(API hợp lệ) > P(API không hợp lệ) tại vị trí gọi; ma trận continual đầy đủ R[t][j]
E2 generation  sinh code tại vị trí gọi, thẻ KB lấy đúng mapping (tách riêng chất lượng KB khỏi chất lượng truy hồi)
E3 end2end     như E2 nhưng phải tự truy hồi: doc / knn / draft
E4 locality    vị trí không liên quan tới KB: RAG có làm hỏng code không
"""
import json
import sys

from common import RESULTS, dump, mappings
from evaluation.score import calls_in_completion, judge
from generation.generate import Generator
from generation.prompts import build
from kb.timeline import CUTOFFS, env_version, snapshots
from retrieval.data import split
from retrieval.index import DocIndex, KnnIndex, draft_lookup
from retrieval.sites import add_site, controls, leaf

PER_MAPPING, PER_INDEX = 15, 150
STEPS = range(len(CUTOFFS))
LAST = len(CUTOFFS) - 1


STYLE, NEAR = "use", True  # chọn trên tập dev bằng run_prompt_dev.py


def cards_for(cond, kbs, t, mids, version, style=STYLE):
    """Các khối ghi chú đưa vào prompt; rỗng khi điều kiện không dùng KB hoặc KB chưa có gì để nói."""
    path, flat = kbs[t]
    out = {"flat": lambda i: flat.card(i, style),
           "path_raw": lambda i: path.card(i, version, "raw"),
           "path": lambda i: path.card(i, version, style)}.get(cond)
    return [c for c in map(out, mids) if c] if out else []


def prompt(cond, kbs, t, mids, r, v, style=STYLE, near=NEAR):
    return build(r["lib"], None if cond == "none" else v, cards_for(cond, kbs, t, mids, v, style), r["site"], near)


def main(name):
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    kbs = snapshots()
    truth = kbs[-1][0]
    test, index = split(PER_MAPPING, PER_INDEX)
    rows = [r for r in map(add_site, test) if r]
    env = {(lib, j): env_version(lib, j) for lib in {r["lib"] for r in rows} for j in STEPS}
    g = Generator(name)

    def save(file, recs):
        with (out / file).open("w", encoding="utf8") as f:
            for x in recs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")

    def base(r, j):
        v = env[r["lib"], j]
        return dict(id=r["id"], lib=r["lib"], side=r["side"], mapping=r["mapping_id"], j=j, version=v,
                    gold=truth.advice(r["mapping_id"], v))

    # E1
    recs, ps, conts = [], [], []
    for r in rows:
        seed = mappings()[r["mapping_id"]]["seed"]
        for j in STEPS:
            b = base(r, j)
            if b["gold"] not in ("replacement", "deprecated"):
                continue
            for cond in ("none", "pin", "flat", "path_raw", "path"):
                for t in (range(j, LAST + 1) if cond in ("flat", "path_raw", "path") else [LAST]):
                    recs.append(dict(b, cond=cond, t=t))
                    ps.append(prompt(cond, kbs, t, [r["mapping_id"]], r, b["version"]))
                    conts.append((leaf(seed["replacement_api"]), leaf(seed["deprecated_api"])))
    for x, (new, old) in zip(recs, g.logprob(ps, conts)):
        x["margin"] = (new - old) * (1 if x["gold"] == "replacement" else -1)
        x["ok"] = x["margin"] > 0
    save("preference.jsonl", recs)

    # E2
    recs, ps = [], []
    for r in rows:
        for j in STEPS:
            b = base(r, j)
            if b["gold"] is None:
                continue
            for cond in ("none", "pin", "flat", "path_raw", "path"):
                recs.append((r, dict(b, cond=cond, t=LAST)))
                ps.append(prompt(cond, kbs, LAST, [r["mapping_id"]], r, b["version"]))
    gens = g.run(ps)
    for (r, x), o in zip(recs, gens):
        x.update(judge(truth, r, x["version"], o), gen=o)
    save("generation.jsonl", [x for _, x in recs])
    pin = {(x["id"], x["j"]): x for _, x in recs if x["cond"] == "pin"}

    # E3: KB ở bước cuối, môi trường ở mọi bước
    ranks = {"doc": DocIndex().rank(rows), "knn": KnnIndex(index).rank(rows)}
    fam = lambda i: mappings()[i]["seed"]["replacement_api"]
    recall = {lib: {m: {f"top{k}": sum(any(fam(i) == fam(r["mapping_id"]) for i in q[:k])
                                       for r, q in zip(rows, rk) if r["lib"] == lib)
                        / sum(r["lib"] == lib for r in rows) for k in (1, 3)} for m, rk in ranks.items()}
              for lib in sorted({r["lib"] for r in rows})}
    dump(recall, out / "retrieval.json")
    recs, ps = [], []
    for n, r in enumerate(rows):
        for j in STEPS:
            b = base(r, j)
            if b["gold"] is None:
                continue
            for cond, mids in (("doc1", ranks["doc"][n][:1]), ("knn1", ranks["knn"][n][:1]),
                               ("knn3", ranks["knn"][n][:3])):
                recs.append((r, dict(b, cond=cond, t=LAST)))
                ps.append(prompt("path", kbs, LAST, mids, r, b["version"]))
            draft = pin[r["id"], j]["gen"]
            bad = invalid_in_draft(kbs[LAST][0], draft, r, b["version"])
            recs.append((r, dict(b, cond="draft", t=LAST, regenerated=bool(bad))))
            ps.append(prompt("path" if bad else "pin", kbs, LAST, bad[:3], r, b["version"]))
    for (r, x), o in zip(recs, g.run(ps)):
        x.update(judge(truth, r, x["version"], o), gen=o)
    save("end2end.jsonl", [x for _, x in recs])

    # E4
    ctrl = controls(rows)
    ck = KnnIndex(index).rank(ctrl)
    v = lambda r: env[r["lib"], LAST]
    res = {"pin": g.run([build(r["lib"], v(r), None, r["site"]) for r in ctrl]),
           "knn1": g.run([prompt("path", kbs, LAST, q[:1], r, v(r)) for r, q in zip(ctrl, ck)]),
           "knn3": g.run([prompt("path", kbs, LAST, q[:3], r, v(r)) for r, q in zip(ctrl, ck)])}
    bad = [invalid_in_draft(kbs[LAST][0], o, r, v(r)) for r, o in zip(ctrl, res["pin"])]
    res["draft"] = g.run([prompt("path" if b else "pin", kbs, LAST, b[:3], r, v(r)) for r, b in zip(ctrl, bad)])
    first = lambda s: next((ln.strip() for ln in s.splitlines() if ln.strip()), "")
    recs = []
    for cond, outs in res.items():
        for r, o, p in zip(ctrl, outs, res["pin"]):
            recs.append(dict(id=r["id"], lib=r["lib"], cond=cond, next_line=first(o), truth=r["truth"],
                             exact=first(o) == r["truth"], changed=first(o) != first(p),
                             kb_api=bool(draft_lookup(first(o), r))))
    save("locality.jsonl", recs)


def invalid_in_draft(kb, draft, r, version):
    """Tra bản nháp vào KB: các mapping mà nháp gọi API không hợp lệ ở phiên bản đích."""
    out = []
    for mid in draft_lookup(draft, r):
        seed = mappings()[mid]["seed"]
        used = {a for a, _ in calls_in_completion(r, draft, [seed["deprecated_api"], seed["replacement_api"]])}
        adv = kb.advice(mid, version)
        if (seed["deprecated_api"] in used and adv == "replacement") or \
           (seed["replacement_api"] in used and adv == "deprecated"):
            out.append(mid)
    return out


if __name__ == "__main__":
    for m in sys.argv[1:] or ["deepseek-1.3b", "qwen-1.5b"]:
        main(m)
        print("xong", m, flush=True)

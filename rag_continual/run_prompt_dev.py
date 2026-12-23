"""Chọn cách viết và vị trí đặt thẻ KB trên tập dev (lấy từ tập index, không trùng hàm với tập test)."""
import sys
from collections import Counter

from common import RESULTS, dump
from evaluation.score import judge
from generation.generate import Generator
from kb.timeline import env_version, snapshots
from retrieval.data import split
from retrieval.sites import add_site
from run_experiment import LAST, PER_INDEX, PER_MAPPING, prompt

PER_GROUP, STEPS = 6, (3, LAST)


def dev_rows():
    seen, out = Counter(), []
    for r in split(PER_MAPPING, PER_INDEX)[1]:
        k = (r["mapping_id"], r["side"])
        if seen[k] < PER_GROUP and (s := add_site(r)):
            seen[k] += 1
            out.append(s)
    return out


if __name__ == "__main__":
    kbs, rows, table = snapshots(), dev_rows(), {}
    truth = kbs[-1][0]
    jobs = [(r, env_version(r["lib"], j)) for r in rows for j in STEPS]
    jobs = [(r, v) for r, v in jobs if truth.advice(r["mapping_id"], v) in ("replacement", "deprecated")]
    grid = [("pin", "use", True)] + [(c, s, n) for c in ("flat", "path") for s in ("full", "use") for n in (False, True)]
    for name in sys.argv[1:] or ["deepseek-1.3b", "qwen-1.5b"]:
        g = Generator(name)
        for cond, style, near in grid:
            outs = g.run([prompt(cond, kbs, LAST, [r["mapping_id"]], r, v, style, near) for r, v in jobs])
            c = Counter(judge(truth, r, v, o)["outcome"] for (r, v), o in zip(jobs, outs))
            key = cond if cond == "pin" else f"{cond} | {style} | {'sát dòng' if near else 'đầu file'}"
            table.setdefault(name, {})[key] = {k: round(100 * c[k] / len(jobs), 1)
                                               for k in ("correct", "outdated", "premature", "none")}
            print(f"{name:14} {key:28} n={len(jobs)} {table[name][key]}", flush=True)
    dump(table, RESULTS / "prompt_dev.json")

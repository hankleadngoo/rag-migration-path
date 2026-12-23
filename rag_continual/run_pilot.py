"""Chọn khuôn prompt chỉ dựa trên điều kiện KHÔNG có RAG (tỉ lệ model gọi tới API đích), tránh tinh chỉnh có lợi cho RAG."""
import sys
from collections import Counter

from evaluation.score import judge
from generation.generate import Generator
from generation.prompts import build
from kb.timeline import CUTOFFS, env_version, snapshots
from retrieval.data import split

if __name__ == "__main__":
    truth, T = snapshots()[-1][0], len(CUTOFFS) - 1
    rows = split(15, 150)[1][::7][:160]  # lấy từ tập index, không đụng tập test
    for name in sys.argv[1:] or ["deepseek-1.3b", "qwen-1.5b"]:
        g = Generator(name)
        for fmt in ("completion", "instruct"):
            ps = [build(r["lib"], env_version(r["lib"], T), None, r["prefix"].rstrip() + "\n") for r in rows]
            if fmt == "instruct":  # khuôn đang dùng trong project/ của nhóm
                ps = [("Complete and output the next line for the following Python function:\n```python\n" + h,
                       c + "```\n") for h, c in ps]
            outs = g.run(ps)
            print(name, fmt, Counter(judge(truth, r, env_version(r["lib"], T), o)["outcome"] for r, o in zip(rows, outs)))
            for o in outs[:3]:
                print("   ", repr(o[:160]))

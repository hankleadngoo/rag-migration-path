"""Đo M1 và M2 của RAG theo migration path trên các thư viện trong RAG_LIBS.

  RAG_LIBS=scipy,seaborn python -X utf8 run_m1m2.py deepseek-1.3b

M1  đúng API + tham số: gọi đúng API của phiên bản, tham số không trái chữ ký, không chép nguyên chữ ký từ ghi chú
M2  gọi API lỗi thời: gọi API đã deprecated hoặc bị gỡ ở phiên bản đó

Hai cấu hình trên cùng model, cùng đoạn code:
  pin   chưa áp dụng: chỉ cho biết phiên bản (# Environment: lib==v)
  path  áp dụng: thêm ghi chú lấy từ chunk migration path đúng của phiên bản đó, đặt sát dòng đang viết
Mỗi lượt là một mẫu code ở một phiên bản môi trường; phiên bản trùng nhau giữa các mốc chỉ tính một lần.
Ghi <kết quả>/m1m2/<model>/<thư viện>.jsonl và <kết quả>/m1m2/mau_<thư viện>.json.
"""
import json
import os
import sys

from common import LIBS, RESULTS, dump, mappings, vkey
from evaluation.copied import copied
from evaluation.score import judge
from generation.generate import Generator, one_line
from kb.timeline import env_version, snapshots
from retrieval.data import split
from retrieval.sites import add_site
from run_experiment import LAST, PER_INDEX, cards_for, prompt

PER_MAPPING = int(os.environ.get("RAG_PER_MAPPING", 15))  # số mẫu code tối đa cho mỗi cặp API, mỗi phía O/U
CONDS = ("pin", "path")


def chunk_of(kb, mid, version):
    """Phiên bản của chunk mà KB dùng để trả lời: mốc gần nhất không mới hơn `version`."""
    return max((s["version"] for s in kb.path.get(mid, []) if vkey(s["version"]) <= vkey(version)), key=vkey, default=None)


def pair(mid):
    s = mappings()[mid]["seed"]
    return f"{s['deprecated_api']} -> {s['replacement_api']}"


def main(name):
    kbs = snapshots()
    kb = kbs[LAST][0]
    rows = [r for r in map(add_site, split(PER_MAPPING, PER_INDEX)[0]) if r]
    out = RESULTS / "m1m2" / name
    out.mkdir(parents=True, exist_ok=True)
    g = Generator(name)
    for lib in LIBS:
        mine = [r for r in rows if r["lib"] == lib]
        envs = sorted({v for j in range(LAST + 1) if (v := env_version(lib, j))}, key=vkey)
        recs, ps = [], []
        for r in mine:
            for j, v in enumerate(envs):
                gold = kb.advice(r["mapping_id"], v)
                if gold is None:
                    continue  # cả hai API đều không dùng được ở bản này
                for c in CONDS:
                    recs.append((r, dict(id=r["id"], lib=lib, side=r["side"], mapping=r["mapping_id"], pair=pair(r["mapping_id"]),
                                         j=j, version=v, gold=gold, chunk=chunk_of(kb, r["mapping_id"], v), cond=c,
                                         note="\n".join(ln for card in cards_for(c, kbs, LAST, [r["mapping_id"]], v) for ln in card))))
                    ps.append(prompt(c, kbs, LAST, [r["mapping_id"]], r, v))
        print(f"[{name}] {lib}: {len(mine)} mẫu code, phiên bản {envs}, {len(ps)} prompt", flush=True)
        dump({r["id"]: dict(context="\n".join(r["site"].splitlines()[-9:-1]), lead=r["site"].splitlines()[-1],
                            original=r["site"].splitlines()[-1] + one_line(r["function"][len(r["site"]):]).rstrip())
              for r in mine}, RESULTS / "m1m2" / f"mau_{lib}.json")
        with (out / f"{lib}.jsonl").open("w", encoding="utf8") as f:
            for (r, x), o in zip(recs, g.run(ps)):
                x.update(judge(kb, r, x["version"], o), gen=o)
                x["copied"] = copied(x)
                x["m1"] = x["outcome"] == "correct" and x["args_ok"] is not False and not x["copied"]
                x["m2"] = x["outcome"] == "outdated"
                f.write(json.dumps(x, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    for m in sys.argv[1:] or ["deepseek-1.3b", "qwen-1.5b"]:
        main(m)
        print("xong", m, flush=True)

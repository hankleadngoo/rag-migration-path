"""Đường dẫn, đọc dữ liệu và thứ tự phiên bản dùng chung."""
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "dataset" / "data"
# Đặt biến môi trường RAG_RESULTS để ghi kết quả vào thư mục khác (kể cả cache sinh code, nên sẽ sinh lại từ đầu).
RESULTS = ROOT / os.environ.get("RAG_RESULTS", "results")
CACHE = ROOT / ".cache"
# Ổ C của máy gần đầy: mọi cache và file tạm nằm trong thư mục này.
os.environ.setdefault("HF_HOME", str(CACHE / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
for _k in ("TMP", "TEMP"):
    os.environ[_k] = str(CACHE / "tmp")
if (CACHE / "pylib").is_dir():  # tokenizers đúng phiên bản, cài riêng cho thí nghiệm (xem README)
    sys.path.insert(0, str(CACHE / "pylib"))
(CACHE / "tmp").mkdir(parents=True, exist_ok=True)

ALL_LIBS = ["numpy", "pandas", "pytorch", "scikit-learn", "scipy", "seaborn", "tensorflow", "transformers"]
# Mặc định numpy + pandas như đợt đầu; đặt RAG_LIBS="scipy,seaborn" (hoặc "all") để chạy thư viện khác.
_want = os.environ.get("RAG_LIBS", "numpy,pandas").replace(" ", "")
LIBS = ALL_LIBS if _want == "all" else [x for x in _want.split(",") if x]
assert set(LIBS) <= set(ALL_LIBS), f"RAG_LIBS chứa thư viện lạ: {set(LIBS) - set(ALL_LIBS)}"
PIN = {"pytorch": "torch"}


def load(path):
    return json.loads(Path(path).read_text("utf8"))


def dump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1), "utf8")


def vkey(v):
    """Thứ tự phiên bản; '1.0' == '1.0.0'."""
    nums = [int(x) for x in re.findall(r"\d+", v.split("+")[0])]
    while nums and nums[-1] == 0:
        nums.pop()
    return tuple(nums)


@lru_cache(None)
def mappings():
    """{mapping_id: bản ghi migration_evolution}"""
    out = {}
    for lib in LIBS:
        for m in load(DATA / lib / "migration_evolution.json"):
            out[m["mapping_id"]] = m
    for c in load(ROOT / "kb" / "corrections.json"):  # đính chính có dẫn nguồn, không sửa dataset gốc
        for s in out.get(c["mapping_id"], {}).get("milestones", []):
            for a in s["api_states"]:
                if a["name"] == c["api"] and vkey(s["version"]) < vkey(c["before"]):
                    a.update(status=c["status"], signatures=c["signatures"])
    return out


@lru_cache(None)
def families():
    """Các mapping chung một replacement API (vd. to_float/to_int32/... -> tf.cast) tạo thành một họ."""
    fam = {}
    for i, m in mappings().items():
        fam.setdefault((m["library"], m["seed"]["replacement_api"]), []).append(i)
    return fam


def family_of(mid):
    m = mappings()[mid]
    return (m["library"], m["seed"]["replacement_api"])

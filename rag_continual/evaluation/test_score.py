"""Kiểm thử nhanh bộ chấm: python -X utf8 evaluation/test_score.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.score import judge  # noqa: E402
from kb.timeline import snapshots  # noqa: E402
from retrieval.data import split  # noqa: E402
from retrieval.sites import add_site  # noqa: E402

truth = snapshots()[-1][0]


def out(mid, lib, site, gen, version):
    return judge(truth, dict(mapping_id=mid, lib=lib, site=site, alias={}), version, gen)["outcome"]


def test_hand_written():
    assert out(3, "numpy", "def f(s):\n    n = np.", "prod(s)\n", "2.0.0") == "correct"
    assert out(3, "numpy", "def f(s):\n    n = np.", "product(s)\n", "2.0.0") == "outdated"
    assert out(3, "numpy", "def f(s):\n    n = np.", "product(s)\n", "1.20.0") == "correct"
    assert out(3, "numpy", "def f(s):\n    n = np.", "sum(s)\n", "2.0.0") == "none"
    assert out(1, "numpy", "def f(s):\n    n = ", "all(s)\n", "2.0.0") == "none"  # all() dựng sẵn
    assert out(4, "pandas", "def f(df):\n    return df.", "map(str)\n", "1.5.1") == "premature"
    assert out(4, "pandas", "def f(df):\n    return df.", "applymap(str)\n", "1.5.1") == "correct"
    assert out(5, "pandas", "def f(df):\n    return df.", "loc[:3]\n", "3.0.0") == "correct"
    # lời gọi nằm ở đầu dòng có sẵn không được tính cho model
    assert out(3, "numpy", "def f(s):\n    n = np.product(s) + np.", "sum(s)\n", "2.0.0") == "none"


def test_original_code():
    """Ghép phần gốc của file vào vị trí gọi: O phải ra API cũ, U phải ra API mới."""
    rows = [r for r in map(add_site, split(15, 150)[0]) if r]
    bad = []
    for r in rows:
        rest = r["function"][len(r["site"]):]
        want = "correct" if r["side"] == "U" else "outdated"
        got = judge(truth, r, {"numpy": "2.0.0", "pandas": "3.0.0"}[r["lib"]], rest)["outcome"]
        if got != want:
            bad.append((r["id"], got, rest[:40]))
    print(f"{len(rows) - len(bad)}/{len(rows)} dòng gốc được chấm đúng", bad[:5])
    assert len(rows) > 300 and not bad


if __name__ == "__main__":
    test_hand_written()
    test_original_code()
    print("đạt")

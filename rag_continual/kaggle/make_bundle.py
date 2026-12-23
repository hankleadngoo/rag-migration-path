"""Đóng gói code và dữ liệu thành một file zip để tải lên Kaggle Dataset.

  python -X utf8 kaggle/make_bundle.py                       numpy + pandas -> kaggle/rag_kaggle.zip
  python -X utf8 kaggle/make_bundle.py --libs rest --out rag_m1m2.zip
      6 thư viện còn lại -> kaggle/rag_m1m2.zip (cho notebook rag_m1m2.ipynb)
Chạy lại mỗi khi sửa code.
"""
import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import ALL_LIBS  # noqa: E402

SKIP = {".cache", "__pycache__", "kaggle", "bao_cao", "thu_nghiem"}
REST = [x for x in ALL_LIBS if x not in ("numpy", "pandas")]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", default="numpy,pandas", help="danh sách cách nhau bởi dấu phẩy, 'rest' (6 thư viện còn lại) hoặc 'all'")
    ap.add_argument("--out", default="rag_kaggle.zip")
    ap.add_argument("--tracks", action="store_true", help="kèm api_source_tracks.json để chạy audit_kb.py (thêm khoảng 60 MB với tensorflow, transformers)")
    a = ap.parse_args()
    libs = {"rest": REST, "all": ALL_LIBS}.get(a.libs, a.libs.split(","))
    assert set(libs) <= set(ALL_LIBS), set(libs) - set(ALL_LIBS)
    base = ROOT.parent
    files = [p for p in ROOT.rglob("*") if p.suffix in (".py", ".json", ".html")
             and not SKIP & set(p.relative_to(ROOT).parts) and not p.relative_to(ROOT).parts[0].startswith("results")]
    for lib in libs:
        files += [base / "dataset" / "data" / lib / f for f in ("O_all.json", "U_all.json", "migration_evolution.json")]
        if a.tracks or lib in ("numpy", "pandas"):
            files.append(base / "migration_path" / lib / "api_source_tracks.json")
    out = ROOT / "kaggle" / a.out
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(files):
            z.write(p, p.relative_to(base).as_posix())
    print(f"{out}: {len(files)} file, {out.stat().st_size / 1e6:.1f} MB, thư viện: {', '.join(libs)}")

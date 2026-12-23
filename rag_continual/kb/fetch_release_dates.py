"""Lấy ngày phát hành của mọi milestone từ PyPI -> kb/release_dates.json (chỉ cần chạy một lần)."""
import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "dataset" / "data"
PYPI = {"pytorch": "torch"}


def key(v):
    """'1.0' và '1.0.0' là cùng một bản phát hành; bỏ các số 0 ở cuối khi so khớp."""
    p = v.split(".")
    while len(p) > 1 and p[-1] == "0":
        p.pop()
    return tuple(p)


def main():
    out, missing = {}, {}
    for path in sorted(DATA.glob("*/migration_evolution.json")):
        lib = path.parent.name
        wanted = {s["version"] for m in json.loads(path.read_text("utf8")) for s in m["milestones"]}
        url = f"https://pypi.org/pypi/{PYPI.get(lib, lib)}/json"
        releases = json.load(urllib.request.urlopen(url, timeout=60))["releases"]
        dates = {key(v): min(f["upload_time"] for f in fs)[:10] for v, fs in releases.items() if fs}
        out[lib] = {v: dates[key(v)] for v in wanted if key(v) in dates}
        missing[lib] = sorted(wanted - set(out[lib]))
        print(lib, "milestone", len(wanted), "có ngày", len(out[lib]), "thiếu", missing[lib])
    (HERE / "release_dates.json").write_text(json.dumps({"dates": out, "missing": missing}, indent=1), "utf8")


if __name__ == "__main__":
    main()

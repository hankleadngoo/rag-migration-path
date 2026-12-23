"""Dòng continual: mỗi bước là một mốc thời gian thật; KB chỉ nhận các bản phát hành trong khoảng vừa qua."""
from common import ROOT, load, mappings, vkey
from kb.store import FlatKB, MigrationPathKB

CUTOFFS = ["2016-12-31", "2018-12-31", "2021-12-31", "2022-12-31", "2023-12-31", "2026-06-30"]
_D = load(ROOT / "kb" / "release_dates.json")["dates"]


def date(lib, version):
    """Ngày phát hành; bản không có trên PyPI lấy ngày của bản liền trước."""
    if version in _D[lib]:
        return _D[lib][version]
    older = [d for v, d in _D[lib].items() if vkey(v) <= vkey(version)]
    return max(older, default="1900-01-01")


def env_version(lib, step):
    """Bản mới nhất của thư viện (trong các milestone) tại thời điểm của bước; không tính bản vá của nhánh cũ."""
    vs = {s["version"] for m in mappings().values() if m["library"] == lib for s in m["milestones"]}
    return max((v for v in vs if date(lib, v) <= CUTOFFS[step]), key=vkey, default=None)  # None: thư viện chưa có mốc nào


def stream(step):
    """Các milestone phát hành trong bước `step` (phần tăng thêm)."""
    lo = CUTOFFS[step - 1] if step else ""
    for i, m in mappings().items():
        for s in m["milestones"]:
            if lo < date(m["library"], s["version"]) <= CUTOFFS[step]:
                yield i, s


def snapshots():
    """[(MigrationPathKB, FlatKB)] sau từng bước; cập nhật tăng dần trên cùng một KB rồi sao chép."""
    import copy
    path, flat, out = MigrationPathKB(), FlatKB(), []
    for t in range(len(CUTOFFS)):
        for i, s in sorted(stream(t), key=lambda x: vkey(x[1]["version"])):
            path.ingest(i, s)
            flat.ingest(i, s)
        snap_p, snap_f = MigrationPathKB(), FlatKB()
        snap_p.path = {k: list(v) for k, v in path.path.items()}
        snap_f.latest = copy.copy(flat.latest)
        out.append((snap_p, snap_f))
    return out

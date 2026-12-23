"""Knowledge base cho RAG, cập nhật liên tục theo dòng phát hành thư viện.

MigrationPathKB  ý tưởng cần kiểm tra: ghi thêm (append-only) từng milestone, trả lời được "ở phiên bản v thì sao".
FlatKB           đối chứng: mỗi mapping chỉ giữ ghi chú mới nhất "cũ -> mới", ghi đè khi có bản phát hành mới.
"""
import re

from common import PIN, mappings, vkey

SIG_MAX = 230


def short_sig(sigs):
    """Một chữ ký gọn cho prompt: bỏ annotation, cắt phần đuôi quá dài.

    Hàm có @overload có nhiều chữ ký; lấy bản ít tham số bắt buộc nhất (vd. Styler.to_html: buf không bắt buộc)."""
    if not sigs:
        return None
    best = min(sigs, key=n_required)  # min giữ bản đứng trước khi bằng nhau
    s = re.sub(r"\s+", " ", strip_annotations(best))
    return s if len(s) <= SIG_MAX else s[:SIG_MAX].rsplit(",", 1)[0] + ", ...)"


def n_required(sig):
    import ast
    try:
        a = ast.parse("def f" + sig[sig.index("("):] + ": pass").body[0].args
    except SyntaxError:
        return 99
    return len(a.posonlyargs + a.args) - len(a.defaults) + sum(d is None for d in a.kw_defaults)


def usage(state, name):
    """Cách gọi API ở một phiên bản: chữ ký, hoặc call_syntax với indexer như DataFrame.loc, hoặc chỉ tên."""
    a = state.get(name, {})
    if a.get("signatures"):
        return short_sig(a["signatures"])
    cs = a.get("call_syntax") or {}
    if cs.get("forms"):  # indexer, vd. pandas.DataFrame.loc as obj.loc[key]
        return f"{name} as {cs['forms'][0]}"
    if cs.get("form"):  # ufunc không có chữ ký Python, vd. scipy.special.betainc(input1, input2, input3)
        return cs["form"]
    return name


def strip_annotations(sig):
    import ast
    i = sig.index("(")
    try:
        a = ast.parse("def f" + sig[i:] + ": pass").body[0].args
    except SyntaxError:
        return sig
    for x in a.posonlyargs + a.args + a.kwonlyargs + [y for y in (a.vararg, a.kwarg) if y]:
        x.annotation = None
    return sig[:i] + "(" + ast.unparse(a) + ")"


class MigrationPathKB:
    def __init__(self):
        self.path = {}  # mapping_id -> [milestone], tăng dần theo phiên bản

    def ingest(self, mapping_id, milestone):
        """Thêm một milestone. Không bao giờ sửa hay xoá milestone đã có."""
        p = self.path.setdefault(mapping_id, [])
        if all(s["version"] != milestone["version"] for s in p):
            p.append(milestone)
            p.sort(key=lambda s: vkey(s["version"]))

    def state(self, mapping_id, version):
        """Trạng thái hiệu lực ở `version`: milestone gần nhất có phiên bản <= version."""
        cur = None
        for s in self.path.get(mapping_id, []):
            if vkey(s["version"]) <= vkey(version):
                cur = s
        return {a["name"]: a for a in cur["api_states"]} if cur else None

    def advice(self, mapping_id, version):
        """API nên dùng ở `version`: 'replacement', 'deprecated', 'both' hoặc None."""
        st = self.state(mapping_id, version)
        if st is None:
            return None
        seed = mappings()[mapping_id]["seed"]
        return decide(st.get(seed["deprecated_api"], {}).get("status"),
                      st.get(seed["replacement_api"], {}).get("status"))

    def history(self, mapping_id):
        """Các sự kiện vòng đời (giới thiệu, deprecated, gỡ bỏ) rút từ đường di trú."""
        events, prev = [], {}
        for s in self.path.get(mapping_id, []):
            for a in s["api_states"]:
                old, new = prev.get(a["name"]), a["status"]
                if old is not None and old != new:
                    verb = {"active": "introduced", "deprecated": "deprecated",
                            "removed": "removed", "absent": "removed"}.get(new)
                    if verb:
                        events.append((s["version"], a["name"], verb))
                prev[a["name"]] = new
        return events

    def card(self, mapping_id, version, style="use"):
        """Ghi chú đưa vào prompt.

        raw   chỉ có lịch sử di trú và chữ ký, LLM phải tự suy ra nên dùng gì
        full  lịch sử + kết luận đã phân giải theo phiên bản + câu cấm dùng API kia
        use   chỉ kết luận đã phân giải, không nhắc tên API không hợp lệ
        """
        m = mappings()[mapping_id]
        dep, rep = m["seed"]["deprecated_api"], m["seed"]["replacement_api"]
        st = self.state(mapping_id, version)
        if st is None:
            return None
        adv, pin = self.advice(mapping_id, version), f"{PIN.get(m['library'], m['library'])} {version}"
        sig = lambda n: usage(st, n)
        if style == "use":
            names = {"replacement": [rep], "deprecated": [dep], "both": [rep]}.get(adv)
            return [f"in {pin} use {sig(names[0])}"] if names else None
        hist = "; ".join(f"{n} {verb} in {v}" for v, n, verb in self.history(mapping_id)) or "no lifecycle change"
        lines = [f"{dep} -> {rep}", f"  history: {hist}"]
        if style == "raw":
            return lines + [f"  signature: {sig(n)}" for n in (dep, rep) if st.get(n, {}).get("signatures")]
        status = lambda n: {"active": "available", "absent": "not available", "removed": "removed",
                            "deprecated": "deprecated"}.get(st.get(n, {}).get("status"), "unknown")
        good, bad = (rep, dep) if adv in ("replacement", "both") else (dep, rep)
        if adv == "both":
            lines.append(f"  in {pin}: both work, {sig(rep)} or {sig(dep)}")
        elif adv:
            lines.append(f"  in {pin}: use {sig(good)}; do not use {bad} ({status(bad)})")
        else:
            lines.append(f"  in {pin}: neither {dep} nor {rep} is available")
        return lines


class FlatKB:
    """Chỉ có ghi chú hiện hành. Bản phát hành mới ghi đè bản cũ, không có thông tin phiên bản."""

    def __init__(self):
        self.latest = {}

    def ingest(self, mapping_id, milestone):
        cur = self.latest.get(mapping_id)
        if cur is None or vkey(milestone["version"]) > vkey(cur["version"]):
            self.latest[mapping_id] = milestone

    def card(self, mapping_id, style="use"):
        s = self.latest.get(mapping_id)
        if s is None:
            return None
        st = {a["name"]: a for a in s["api_states"]}
        seed = mappings()[mapping_id]["seed"]
        dep, rep = seed["deprecated_api"], seed["replacement_api"]
        if st.get(dep, {}).get("status") in (None, "active"):
            return None  # chưa có thông báo deprecated nên tài liệu phẳng chưa có gì để nói
        new = usage(st, rep)
        return [f"use {new}"] if style == "use" else [f"{dep} is deprecated, use {new} instead"]


def decide(dep, rep):
    """Nhãn chuẩn cho một cặp trạng thái. Deprecated còn chạy được nhưng phải ưu tiên replacement nếu đã có."""
    if rep == "active":
        return "both" if dep == "active" else "replacement"
    if dep in ("active", "deprecated"):
        return "deprecated"
    return None

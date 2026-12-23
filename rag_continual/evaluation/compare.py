"""Tạo results/KET_QUA.md: so sánh không áp dụng và có áp dụng RAG theo migration path, mọi số đều tính từ bản ghi thô."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import PIN, RESULTS, mappings  # noqa: E402
from evaluation.copied import strict  # noqa: E402
from evaluation.report import LAST, at, ci, mean, pct, read  # noqa: E402

MODELS = {"deepseek-1.3b": "DeepSeek-Coder-1.3B", "qwen-1.5b": "Qwen2.5-Coder-1.5B"}
good = strict  # không tính các ca model chép nguyên chữ ký từ ghi chú
wrong = lambda r: float(r["outcome"] in ("outdated", "premature"))


def md(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def sign(x):
    return f"{100*x[0]:+.1f} [{100*x[1]:+.1f}; {100*x[2]:+.1f}]"


def changed(before, after):
    """(% ca sai được sửa, % ca đúng bị hỏng) khi chuyển từ before sang after."""
    b = {(r["id"], r["j"]): r for r in before}
    bad = [a["outcome"] == "correct" for a in after if wrong(b[a["id"], a["j"]])]
    right = [a["outcome"] != "correct" for a in after if b[a["id"], a["j"]]["outcome"] == "correct"]
    return mean(bad), mean(right), len(bad), len(right)


def continual(pref):
    """{cách làm: (ACC trung bình cuối, BWT)} tính trên M5; model đóng băng không thay đổi nên BWT = 0."""
    R = lambda c, t, j: mean(float(r["ok"]) for r in pref if r["cond"] == c and r["t"] == t and r["j"] == j)
    out = {"pin": (mean(R("pin", LAST, j) for j in range(LAST + 1)), 0.0)}
    for c in ("flat", "path"):
        out[c] = (mean(R(c, LAST, j) for j in range(LAST + 1)), mean(R(c, LAST, j) - R(c, j, j) for j in range(LAST)))
    return out


def section(name, title):
    d = RESULTS / name
    pref, gen = read(d / "preference.jsonl"), read(d / "generation.jsonl")
    one = {c: [r for r in gen if r["cond"] == c and r["gold"] != "both"] for c in ("pin", "flat", "path")}
    pick = lambda c, f: [r for r in one[c] if f(r)]
    out = [f"## {title}\n", "### Không áp dụng và có áp dụng idea (truy hồi đúng thẻ KB)\n"]
    rows = []
    p = {c: at(pref, c) for c in ("pin", "path")}
    ok = lambda r: float(r["ok"])
    lines = [("M1. Đúng API + tham số ↑", good, one), ("M2. Gọi API lỗi thời ↓", lambda r: float(r["outcome"] == "outdated"), one),
             ("M3. Gọi API chưa tồn tại ↓", lambda r: float(r["outcome"] == "premature"), one),
             ("M4. Không gọi API đích ↓", lambda r: float(r["outcome"] == "none"), one),
             ("M5. Xác suất nghiêng về API đúng ↑", ok, p)]
    for label, f, src in lines:
        rows.append([label, pct(mean(map(f, src["pin"]))), pct(mean(map(f, src["path"]))), sign(ci(src["pin"], src["path"], f))])
    out.append(md(["Metric (%)", "Không áp dụng", "Có áp dụng", "Chênh lệch, điểm % [CI 95%]"], rows))
    fx, br, nb, nr = changed(one["pin"], one["path"])
    out.append(f"M6. Trong {nb} ca model vốn gọi sai, idea sửa được **{pct(fx)}%**. "
               f"M7. Trong {nr} ca vốn đúng, idea làm hỏng **{pct(br)}%**.\n")

    out.append("### M1 theo nhóm (%)\n")
    rows = []
    for label, f in (("numpy", lambda r: r["lib"] == "numpy"), ("pandas", lambda r: r["lib"] == "pandas"),
                     ("Cần API mới", lambda r: r["gold"] == "replacement"), ("Cần API cũ", lambda r: r["gold"] == "deprecated")):
        a, b, c = (pick(x, f) for x in ("pin", "flat", "path"))
        rows.append([label, len(a), *(pct(mean(map(good, z))) for z in (a, b, c))])
    out.append(md(["Nhóm", "Số lượt", "Không áp dụng", "RAG phẳng (đối chứng)", "RAG migration path"], rows))

    out.append("### M1 theo cặp API (%)\n")
    rows = []
    for m in sorted({r["mapping"] for r in gen}):
        s = mappings()[m]["seed"]
        z = [pick(c, lambda r: r["mapping"] == m) for c in ("pin", "path")]
        rows.append([f"`{s['deprecated_api']}` → `{s['replacement_api'].split('.')[-1]}`", len(z[0]),
                     *(pct(mean(map(good, x))) for x in z)])
    out.append(md(["Cặp API", "Số lượt", "Không áp dụng", "Có áp dụng"], rows))

    cl = continual(pref)
    rows = [["Không áp dụng (model đóng băng)", pct(cl["pin"][0]), "0.0"]]
    for c, label in (("flat", "RAG phẳng"), ("path", "RAG migration path")):
        rows.append([label, pct(cl[c][0]), f"{100*cl[c][1]:+.1f}"])
    out += ["### Continual learning qua 6 mốc 2016–2026 (tính trên M5)\n",
            md(["Cách làm", "M8. ACC trung bình cuối (%)", "M9. BWT, điểm % (âm = quên)"], rows)]

    if (d / "end2end.jsonl").exists() and (d / "locality.jsonl").exists():
        e2e, loc = read(d / "end2end.jsonl"), read(d / "locality.jsonl")
        rows = [["Không áp dụng", pct(mean(map(good, one["pin"]))), pct(mean(map(wrong, one["pin"]))), "–", "–", "0.0"]]
        for c, label in (("doc1", "Nhúng tài liệu KB, top-1"), ("knn1", "Code tương tự, top-1"),
                         ("knn3", "Code tương tự, top-3"), ("draft", "Viết nháp → tra KB → sửa")):
            z = [r for r in e2e if r["cond"] == c and r["gold"] != "both"]
            fx, br, *_ = changed(one["pin"], z)
            L = [r["changed"] for r in loc if r["cond"] == c]
            rows.append([label, pct(mean(map(good, z))), pct(mean(map(wrong, z))), pct(fx), pct(br), pct(mean(L))])
        out += ["### Khi RAG phải tự truy hồi (%)\n",
                md(["Cách truy hồi", "M1 ↑", "Gọi sai phiên bản (M2+M3) ↓", "M6 sửa ca sai ↑", "M7 hỏng ca đúng ↓",
                    "M10 đổi dòng không liên quan ↓"], rows)]
    else:
        out.append("*E3 và E4 của model này chưa chạy xong.*\n")
    return "\n".join(out), one


def examples(one, k=6):
    b, seen, rows = {(r["id"], r["j"]): r for r in one["pin"]}, set(), []
    for r in one["path"]:
        p = b[r["id"], r["j"]]
        if good(r) and wrong(p) and (r["mapping"], r["gold"]) not in seen and len(rows) < k:
            seen.add((r["mapping"], r["gold"]))
            cell = lambda s: "`" + s.strip()[:60].replace("|", "\\|").replace("`", "'") + "`"
            rows.append([f"{PIN.get(r['lib'], r['lib'])} {r['version']}", cell(p["gen"]), cell(r["gen"])])
    return md(["Môi trường", "Không áp dụng (sai)", "Có áp dụng (đúng)"], rows)


def main():
    parts, ex = [], None
    for name, title in MODELS.items():
        if (RESULTS / name / "generation.jsonl").exists():
            text, one = section(name, title)
            parts.append(text)
            ex = ex or examples(one)
    n = len(one["pin"])
    head = f"""# Kết quả: RAG theo migration path trên numpy và pandas

**Không áp dụng** = model chỉ được cho biết phiên bản thư viện (`# Environment: pandas==2.1.0`).
**Có áp dụng** = thêm một dòng ghi chú lấy từ KB migration path, đã tra theo đúng phiên bản đó.
Hai bên dùng cùng model, cùng đoạn code, cùng cách sinh (greedy).

Dữ liệu: {len({r['id'] for r in one['pin']})} mẫu code từ `O_all`/`U_all`, 13 cặp API (3 numpy, 10 pandas), 6 mốc môi trường.
Mỗi mẫu được thử ở nhiều phiên bản. Các bảng tính trên {n} lượt mà đúng một trong hai API là lựa chọn đúng.
Model được cho code tới ngay trước tên API (vd. `x = np.`) rồi viết tiếp.

## Metrics

| | Metric | Cách tính |
|---|---|---|
| M1 | Đúng API + tham số | Lời gọi sinh ra dùng đúng API ở phiên bản đích, tham số không trái chữ ký của phiên bản đó, và không chép nguyên chữ ký từ ghi chú. **Metric chính.** |
| M2 | Gọi API lỗi thời | Gọi API đã deprecated hoặc bị gỡ ở phiên bản đích |
| M3 | Gọi API chưa tồn tại | Gọi API mới trong phiên bản chưa có nó |
| M4 | Không gọi API đích | Viết hàm khác, không hẳn là sai (vd. `np.sum` thay vì `np.prod`) |
| M5 | Xác suất nghiêng về API đúng | P(API đúng) > P(API sai) tại vị trí gọi. Không phụ thuộc M4 |
| M6, M7 | Sửa ca sai, hỏng ca đúng | So từng lượt trước và sau khi áp dụng, xét theo tên API |
| M8, M9 | ACC cuối, BWT | Metric continual learning. BWT = độ chính xác trên môi trường cũ sau mốc cuối trừ ngay sau mốc đó |
| M10 | Đổi dòng không liên quan | Ở vị trí không cần API nào trong KB, tỉ lệ dòng bị đổi so với không áp dụng |

M1 và M4 có một phần do ghi chú mách tên API. M5 và M6 phản ánh đúng hơn việc sửa kiến thức phiên bản.
CI 95%: bootstrap 2.000 lần theo mẫu code.

## Ví dụ (DeepSeek)

{ex}
"""
    tail = """## Giới hạn

- Chấm bằng phân tích tĩnh (tên API, tham số), chưa chạy code.
- Nhóm "Cần API cũ" chỉ gồm `applymap` và `Styler.render` (59 mẫu code).
- BWT = 0 của migration path là hệ quả của thiết kế: KB chỉ ghi thêm và tra theo phiên bản.
- Các bảng "truy hồi đúng thẻ KB" là mức trần. Mức thực tế xem bảng tự truy hồi.
- `DataFrame.items` và `Series.items` trước 0.21 đã được đính chính (`kb/corrections.json`).
"""
    (RESULTS / "KET_QUA.md").write_text(head + "\n" + "\n".join(parts) + "\n" + tail, "utf8")
    print((RESULTS / "KET_QUA.md").read_text("utf8"))


if __name__ == "__main__":
    main()

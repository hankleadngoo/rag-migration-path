"""Cùng một khuôn prompt cho mọi điều kiện; chỉ khác phần ghi chú lấy từ KB."""
from common import PIN


def build(lib, version, cards, code, near=True):
    """-> (phần đầu luôn giữ nguyên, phần code được phép cắt bên trái).

    version=None: không cho biết phiên bản. near=True đặt ghi chú thành comment ngay trên dòng đang viết,
    near=False đặt ở đầu file, trước hàm."""
    head = f"# Environment: {PIN.get(lib, lib)}=={version}\n" if version else ""
    if not cards:
        return head, code
    notes = [ln for c in cards for ln in c]
    if not near:
        return head + "# API notes for this environment:\n" + "".join(f"# {ln}\n" for ln in notes), code
    cut = code.rfind("\n") + 1
    line = code[cut:]
    pad = line[: len(line) - len(line.lstrip())] if line.strip() else indent_before(code)
    return head, code[:cut] + "".join(f"{pad}# {ln}\n" for ln in notes) + line


def indent_before(code):
    """Thụt lề của dòng có nội dung gần nhất (dùng khi vị trí cần viết ở đầu dòng mới)."""
    last = next((ln for ln in reversed(code.splitlines()) if ln.strip()), "")
    return last[: len(last) - len(last.lstrip())]

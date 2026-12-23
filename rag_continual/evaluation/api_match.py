"""Nhận diện lời gọi API đích trong code sinh ra và kiểm tra tham số theo chữ ký ở phiên bản đích."""
import ast
import builtins
import re
import warnings

from common import families, mappings

warnings.filterwarnings("ignore", category=SyntaxWarning)

ROOTS = {
    "numpy": {"np": "numpy"},
    "pandas": {"pd": "pandas"},
    "pytorch": {"F": "torch.nn.functional", "nn": "torch.nn", "LA": "torch.linalg", "linalg": "torch.linalg"},
    "scikit-learn": {"metrics": "sklearn.metrics", "datasets": "sklearn.datasets",
                     "mixture": "sklearn.mixture", "preprocessing": "sklearn.preprocessing"},
    "scipy": {"sp": "scipy", "stats": "scipy.stats", "special": "scipy.special", "integrate": "scipy.integrate",
              "signal": "scipy.signal", "interpolate": "scipy.interpolate", "linalg": "scipy.linalg",
              "misc": "scipy.misc"},
    "seaborn": {"sns": "seaborn", "sb": "seaborn"},
    "tensorflow": {"tf": "tensorflow"},
    "transformers": {},
}
# Tên khác của cùng một hàm, chỉ liệt kê các bí danh chắc chắn.
SAME = {"tensorflow.argmax": "tensorflow.math.argmax", "tensorflow.argmin": "tensorflow.math.argmin"}
CALL = re.compile(r"(?<![\w.])((?:[A-Za-z_]\w*)(?:\s*\.\s*[A-Za-z_]\w*)*|(?:\.\s*[A-Za-z_]\w*)+)\s*([(\[])")


def is_member(api):
    """pandas.DataFrame.map, transformers.X.freeze_...: phương thức của một lớp."""
    p = api.split(".")
    return len(p) > 2 and p[-2][:1].isupper()


def blank_strings_and_comments(code):
    """Thay chuỗi và comment bằng khoảng trắng, giữ nguyên vị trí ký tự."""
    pat = r"'''.*?'''|\"\"\".*?\"\"\"|'(?:\\.|[^'\\\n])*'|\"(?:\\.|[^\"\\\n])*\"|#[^\n]*"
    return re.sub(pat, lambda m: re.sub(r"[^\n]", " ", m.group()), code, flags=re.S)


def root_aliases(lib, alias_dict):
    out = dict(ROOTS[lib])
    for k, v in (alias_dict or {}).items():
        a, b = k.split("."), v.split(".")
        while len(a) > 1 and len(b) > 1 and a[-1] == b[-1]:
            a.pop(), b.pop()
        if len(a) == 1 and len(b) >= 1 and "." in k and a != b:
            out[a[0]] = ".".join(b)
    return out


def family_apis(fam):
    deps = [mappings()[i]["seed"]["deprecated_api"] for i in families()[fam]]
    return list(dict.fromkeys(deps)), fam[1]


def resolve(name, bracket, lib, apis, aliases, alias_dict):
    """Tên trong code -> API trong `apis`, hoặc None. Bí danh lấy từ import thật của file gốc."""
    name = re.sub(r"\s+", "", name)
    parts = name.lstrip(".").split(".")
    for api in apis:
        if is_member(api) and parts[-1] == api.split(".")[-1] and ("." in name):
            if bracket == "(" or parts[-1] == "loc":
                return api
    if bracket != "(" or name.startswith("."):
        return None
    # import thật của file gốc có quyền quyết định với tên đứng một mình
    if alias_dict and parts[0] in alias_dict and len(parts) <= 2:
        full = alias_dict[parts[0]].split(".") + parts[1:]
    elif parts[0] in aliases:
        full = aliases[parts[0]].split(".") + parts[1:]
    else:
        full = parts
    full = ".".join(full)
    full = SAME.get(full, full)
    flat = [a for a in apis if not is_member(a)]
    for api in sorted(flat, key=len, reverse=True):
        if full == api or full.startswith(api + "."):
            return api
    if hasattr(builtins, parts[0]):
        return None  # all(...), map(...) là hàm dựng sẵn khi file không import tên đó từ thư viện
    # `from x import y` mà ta không thấy: nhận theo đuôi tên khi đuôi chỉ khớp một API
    hits = [a for a in flat if a.endswith("." + full) or a.endswith("." + full.split(".")[0])] if len(parts) <= 3 else []
    return hits[0] if len(hits) == 1 else None


def first_block(gen):
    """Giữ phần thân hàm đang viết: dừng ở def/class/khối markdown tiếp theo."""
    cut = re.search(r"\n(?:def |class |@|```|if __name__|# Environment)", gen)
    return gen[:cut.start()] if cut else gen


def find_calls(code, lib, apis, alias_dict=None):
    """[(api, vị trí ngay sau tên, chuỗi tham số hoặc None nếu bị cắt)] theo thứ tự xuất hiện."""
    clean, aliases, out = blank_strings_and_comments(code), root_aliases(lib, alias_dict), []
    for m in CALL.finditer(clean):
        if re.search(r"\b(def|class)\s+$", clean[: m.start()]):
            continue
        api = resolve(m.group(1), m.group(2), lib, apis, aliases, alias_dict)
        if api:
            name = re.sub(r"\s+", "", m.group(1))
            direct = name.split(".")[-1] == api.split(".")[-1]
            out.append((api, m.end(1), arguments(code, clean, m.end() - 1) if direct and m.group(2) == "(" else None))
    return out


def arguments(code, clean, i):
    depth = 0
    for j in range(i, len(clean)):
        depth += clean[j] in "([{"
        depth -= clean[j] in ")]}"
        if depth == 0:
            return code[i + 1: j]
    return None


def bind(args, signatures):
    """True/False nếu lời gọi khớp một chữ ký; None khi không đủ thông tin để kết luận."""
    if args is None or not signatures:
        return None
    try:
        call = ast.parse("f(" + args + ")", mode="eval").body
    except (SyntaxError, ValueError):
        return None
    if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
        return None
    npos, kws, known = len(call.args), {k.arg for k in call.keywords}, False
    for s in signatures:
        try:
            a = ast.parse("def f" + s[s.index("("):] + ": pass").body[0].args
        except (SyntaxError, ValueError):
            continue
        known = True
        pos = [x.arg for x in a.posonlyargs + a.args]
        required = pos[: len(pos) - len(a.defaults)]
        if pos and pos[0] in ("self", "cls"):
            pos, required = pos[1:], [r for r in required if r not in ("self", "cls")]
        if npos > len(pos) and not a.vararg:
            continue
        used = set(pos[:npos])
        if used & kws:
            continue
        kwonly = [x.arg for x in a.kwonlyargs]
        if not a.kwarg and kws - set(pos) - set(kwonly):
            continue
        need = set(required) | {k for k, d in zip(kwonly, a.kw_defaults) if d is None}
        if need - used - kws:
            continue
        return True
    return False if known else None

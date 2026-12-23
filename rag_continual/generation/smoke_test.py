"""Nạp thật từng model trên GPU, sinh vài token và so với giá trị chuẩn đo trên máy tham chiếu.

  python -X utf8 generation/smoke_test.py deepseek-1.3b qwen-1.5b
Mã thoát 3: log-xác suất lệch chuẩn quá 0,15, tức GPU này tính khác máy tham chiếu (đã gặp với Qwen fp16 trên T4).
Khi đó đặt RAG_DTYPE=float32 rồi chạy lại.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generation.generate import Generator  # noqa: E402

HEAD = "# Environment: numpy==2.0.0\n"
CODE = "import numpy as np\n\ndef n_elements(shape):\n    "
NOTE = "# in numpy 2.0.0 use numpy.prod(a, axis=None)\n    "
# Đo trên RTX 4060 (fp16, trùng với fp32): log P của `prod(` và `product(` sau ghi chú.
REF = {"deepseek-1.3b": (-0.018, -6.487), "qwen-1.5b": (-2.785, -10.034)}
TOL = 0.15

if __name__ == "__main__":
    off = []
    for m in sys.argv[1:] or list(REF):
        g = Generator(m)
        g.cache, g.scores = {}, {}  # luôn tính thật, không đọc cache
        before, after = g.run([(HEAD, CODE + "return np."), (HEAD, CODE + NOTE + "return np.")])
        (new, old), = g.logprob([(HEAD, CODE + NOTE + "return np.")], [("prod(", "product(")])
        gap = max(abs(new - REF[m][0]), abs(old - REF[m][1])) if m in REF else 0.0
        print(f"{m} ({os.environ.get('RAG_DTYPE', 'float16')})\n  không ghi chú: np.{before.strip()}\n  có ghi chú:    np.{after.strip()}\n"
              f"  log P: prod {new:.3f}, product {old:.3f} | chuẩn {REF.get(m)} | lệch {gap:.3f}", flush=True)
        assert after.strip() and new > old, "model sinh ra kết quả bất thường"
        if gap > TOL:
            off.append(m)
        g.model = None
    if off:
        print("LỆCH CHUẨN:", ", ".join(off), "- GPU này tính khác máy tham chiếu; thử RAG_DTYPE=float32")
        sys.exit(3)
    print("chạy thử đạt")

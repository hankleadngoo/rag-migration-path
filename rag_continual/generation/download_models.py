"""Tải model vào .cache/models (không dùng symlink, vốn cần quyền admin trên Windows)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CACHE  # noqa: E402

MODELS = {"deepseek-1.3b": "deepseek-ai/deepseek-coder-1.3b-instruct",
          "qwen-1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct"}

if __name__ == "__main__":
    from huggingface_hub import snapshot_download
    for name in sys.argv[1:] or MODELS:
        print(snapshot_download(MODELS[name], local_dir=CACHE / "models" / name, token=False,
                                allow_patterns=["*.json", "*.safetensors", "*.txt"]), flush=True)

"""Sinh tham lam và tính log-xác suất theo lô, có cache theo (model, prompt) để không chạy lại phần trùng."""
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CACHE, RESULTS  # noqa: E402

MAX_CODE, MAX_NEW = 800, 40


def one_line(text):
    """Chỉ giữ tới hết dòng có nội dung đầu tiên: đó là dòng chứa vị trí cần viết."""
    out = []
    for ln in text.splitlines(keepends=True):
        out.append(ln)
        if ln.strip():
            break
    return "".join(out)


class Generator:
    def __init__(self, name, batch_tokens=7000, max_batch=32):
        self.name, self.batch_tokens, self.max_batch = name, batch_tokens, max_batch
        self.file = RESULTS / "generations" / f"{name}.jsonl"
        self.score_file = RESULTS / "generations" / f"{name}.scores.jsonl"
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.cache, self.scores = self._read(self.file), self._read(self.score_file)
        self.model = None

    @staticmethod
    def _read(path):
        if not path.exists():
            return {}
        out = {}
        for ln in path.read_text("utf8", errors="replace").split("\n"):
            try:
                r = json.loads(ln)
                out[r["k"]] = r["out"]
            except json.JSONDecodeError:  # dòng ghi dở khi lần chạy trước bị ngắt: sinh lại mẫu đó
                pass
        return out

    @staticmethod
    def key(*parts):
        return hashlib.sha1("\0".join(parts).encode()).hexdigest()

    def ids(self, header, code):
        """Code dài bị cắt bên trái, phần ghi chú luôn được giữ nguyên."""
        return self.tok(header).input_ids + self.tok(code, add_special_tokens=False).input_ids[-MAX_CODE:]

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        gc.collect()  # model trước còn bị giữ bởi tham chiếu vòng
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(0.8)  # tràn sang RAM trên Windows chậm hơn hàng chục lần
        # Cộng dồn phép nhân fp16 bằng fp32. Qwen có activation rất lớn, nên cộng dồn fp16 làm lệch kết quả trên một số GPU.
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        path = CACHE / "models" / self.name
        self.tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        self.tok.pad_token = self.tok.pad_token or self.tok.eos_token
        dtype = getattr(torch, os.environ.get("RAG_DTYPE", "float16"))  # float32 khi GPU tính fp16 lệch (xem smoke_test.py)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, device_map="cuda").eval()

    def _line_stop(self):
        """Dừng từng mẫu khi đã viết xong một dòng có nội dung (giải mã từng token chiếm phần lớn thời gian)."""
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        if not hasattr(self, "_nl"):
            toks = [self.tok.decode([i]) for i in range(self.model.config.vocab_size)]
            self._nl = torch.tensor(["\n" in t for t in toks], device="cuda")
            self._ink = torch.tensor([bool(t.split("\n")[0].strip()) for t in toks], device="cuda")

        class Stop(StoppingCriteria):
            seen = None

            def __call__(s, ids, scores, **kw):
                last = ids[:, -1]
                s.seen = self._ink[last] if s.seen is None else s.seen | self._ink[last]
                return s.seen & self._nl[last]
        return StoppingCriteriaList([Stop()])

    def _batches(self, items, size, step, every):
        """Chạy step(lô) lần lượt. Hết VRAM thì dọn bộ nhớ và thử lại đúng lô đó, vẫn hết thì chia đôi dần."""
        import torch
        i, t0, shown, fails = 0, time.time(), 0, 0
        while i < len(items):
            part = items[i:i + max(1, size(len(items[i][1])) >> max(0, fails - 1))]
            try:
                step(part)
                oom = False
            except torch.cuda.OutOfMemoryError:
                if len(part) == 1 and fails:
                    raise
                oom = True
            if oom:  # dọn ngoài khối except, vì traceback còn giữ các tensor
                fails += 1
                gc.collect()
                torch.cuda.empty_cache()
                continue
            fails = 0
            i += len(part)
            if i - shown >= every or i == len(items):
                shown = i
                print(f"  {i}/{len(items)}  {i/max(time.time()-t0, 1e-9):.1f} mẫu/s", flush=True)

    def run(self, prompts):
        """prompts: [(header, code)] -> [phần còn lại của dòng đang viết]."""
        keys = [self.key(h, c, str(MAX_NEW)) for h, c in prompts]
        todo = {k: p for k, p in zip(keys, prompts) if k not in self.cache}
        if todo:
            import torch
            if self.model is None:
                self._load()
            items = sorted(((k, self.ids(h, c)) for k, (h, c) in todo.items()), key=lambda x: -len(x[1]))
            print(f"[{self.name}] {len(prompts)} prompt, sinh mới {len(items)}", flush=True)
            with self.file.open("a", encoding="utf8") as f:
                def step(part):
                    enc = self.tok.pad({"input_ids": [x[1] for x in part]}, return_tensors="pt").to("cuda")
                    with torch.inference_mode():
                        out = self.model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                                                  stopping_criteria=self._line_stop(),
                                                  temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                                                  pad_token_id=self.tok.pad_token_id)
                    for (k, _), o in zip(part, out[:, enc.input_ids.shape[1]:]):
                        self.cache[k] = self.tok.decode(o, skip_special_tokens=True)
                        f.write(json.dumps({"k": k, "out": self.cache[k]}, ensure_ascii=False) + "\n")

                self._batches(items, lambda n: min(self.max_batch, 10000 // (n + MAX_NEW)), step, 500)
        return [one_line(self.cache[k]) for k in keys]

    def _opens(self, char):
        """Mặt nạ các token bắt đầu bằng dấu ngoặc `char`. Tokenizer hay gộp `(` với chữ theo sau (vd. `(shape`)."""
        import torch
        if not hasattr(self, "_open"):
            self._open = {}
            self._text = [self.tok.decode([i]) for i in range(self.model.config.vocab_size)]
        if char not in self._open:
            self._open[char] = torch.tensor([t.startswith(char) for t in self._text], device="cuda")
        return self._open[char]

    def logprob(self, prompts, conts):
        """prompts[i] = (header, code), conts[i] = các ứng viên dạng `tên(` hoặc `tên[` -> [[log P(ứng viên | prompt)]].

        Xác suất của dấu ngoặc là tổng trên mọi token bắt đầu bằng ngoặc đó, không chỉ token ngoặc đứng riêng.
        Mỗi prompt chỉ chạy qua model một lần; các ứng viên dùng lại KV cache."""
        keys = [self.key("ngoặc", h, c, *cs) for (h, c), cs in zip(prompts, conts)]
        todo = {k: (p, cs) for k, p, cs in zip(keys, prompts, conts) if k not in self.scores}
        if todo:
            import torch
            if self.model is None:
                self._load()
            items = sorted(((k, self.ids(*p), cs) for k, (p, cs) in todo.items()), key=lambda x: -len(x[1]))
            print(f"[{self.name}] {len(prompts)} prompt cần so điểm, tính mới {len(items)}", flush=True)
            with self.score_file.open("a", encoding="utf8") as f:
                def step(part):
                    enc = self.tok.pad({"input_ids": [x[1] for x in part]}, return_tensors="pt").to("cuda")
                    mask = enc.attention_mask
                    pos = (mask.cumsum(-1) - 1).clamp(min=0)
                    got = [[] for _ in part]
                    with torch.inference_mode():
                        o = self.model(input_ids=enc.input_ids, attention_mask=mask, position_ids=pos,
                                       logits_to_keep=1, use_cache=True)
                        first, cache, length = o.logits.float().log_softmax(-1), o.past_key_values, mask.shape[1]
                        for n in range(max(len(x[2]) for x in part)):
                            names = [self.tok(x[2][n][:-1], add_special_tokens=False).input_ids for x in part]
                            w = max(map(len, names))
                            ids = torch.tensor([t + [self.tok.pad_token_id] * (w - len(t)) for t in names], device="cuda")
                            m2 = torch.cat([mask, mask.new_ones(len(part), w)], 1)
                            p2 = pos[:, -1:] + 1 + torch.arange(w, device="cuda")
                            o2 = self.model(input_ids=ids, attention_mask=m2, position_ids=p2,
                                            past_key_values=cache, use_cache=True)
                            lp = torch.cat([first, o2.logits.float().log_softmax(-1)], 1)  # lp[j, q]: phân phối sau q token của tên
                            name_lp = lp[:, :-1].gather(-1, ids[..., None])[..., 0]
                            for j, t in enumerate(names):
                                bracket = lp[j, len(t)][self._opens(part[j][2][n][-1])].logsumexp(0)
                                got[j].append(float(name_lp[j, :len(t)].sum() + bracket))
                            cache.crop(length)
                    for (k, _, _), v in zip(part, got):
                        self.scores[k] = v
                        f.write(json.dumps({"k": k, "out": v}) + "\n")

                self._batches(items, lambda n: min(48, self.batch_tokens // n), step, 1000)
        return [self.scores[k] for k in keys]

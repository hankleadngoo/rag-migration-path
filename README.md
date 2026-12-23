# RAG theo migration path: sinh code đúng API theo phiên bản thư viện

Model sinh code thường viết API theo kiến thức lúc huấn luyện, không theo phiên bản mà dự án đang ghim. Ví dụ: viết `df.applymap` khi dự án dùng pandas 2.1 (đã deprecated), hoặc viết `df.map` khi dự án còn ở pandas 1.5 (chưa có).

Repo này kiểm chứng một ý tưởng: dựng knowledge base (KB) cho RAG từ **migration path** của từng cặp API cũ → mới. Mỗi chunk của KB ghi trạng thái của một cặp API ở một mốc phiên bản. Khi model sắp viết lời gọi hàm, ta tra KB theo phiên bản của dự án, rồi đặt một dòng ghi chú ngay trên dòng đang viết, ví dụ `# in pandas 1.5.1 use pandas.DataFrame.applymap(...)`.

**Kết quả chính** (8 thư viện, 145 cặp API, 7.368 lượt, khi đưa đúng chunk vào prompt):

| Model | M1 đúng API + tham số: chưa áp dụng → áp dụng | M2 số lượt gọi API lỗi thời: chưa áp dụng → áp dụng |
|---|---|---|
| DeepSeek-Coder-1.3B-Instruct | 35,5% → **74,2%** (+38,7 điểm, CI 95% [+36,3; +40,9]) | 644 → **122** |
| Qwen2.5-Coder-1.5B-Instruct | 9,6% → **22,6%** (+12,9 điểm) | 857 → **602** |

Chi tiết theo thư viện ở [rag_continual/thu_nghiem/TONG_HOP_8_THU_VIEN.md](rag_continual/thu_nghiem/TONG_HOP_8_THU_VIEN.md). Báo cáo đầy đủ (Word) ở [rag_continual/bao_cao/Bao_cao_RAG_migration_path.docx](rag_continual/bao_cao/Bao_cao_RAG_migration_path.docx).

---

## Mục lục

1. [Bài toán](#1-bài-toán)
2. [Phương pháp](#2-phương-pháp)
3. [Cách đánh giá](#3-cách-đánh-giá)
4. [Kết quả](#4-kết-quả)
5. [Hạn chế đã biết](#5-hạn-chế-đã-biết)
6. [Cài đặt](#6-cài-đặt)
7. [Chạy lại trên máy](#7-chạy-lại-trên-máy)
8. [Chạy trên Kaggle](#8-chạy-trên-kaggle)
9. [Cấu trúc thư mục](#9-cấu-trúc-thư-mục)
10. [Định dạng dữ liệu](#10-định-dạng-dữ-liệu)

---

## 1. Bài toán

Thư viện Python đổi API qua các phiên bản. API cũ bị deprecated rồi bị gỡ, API thay thế chỉ xuất hiện từ một phiên bản nào đó. Model sinh code không biết dự án đang dùng phiên bản nào, nên mắc hai kiểu lỗi:

- **Lỗi thời:** gọi API cũ ở phiên bản đã có API mới, ví dụ `np.product` ở numpy 2.0.
- **Quá sớm:** gọi API mới ở phiên bản chưa có nó, ví dụ `DataFrame.map` ở pandas 1.5.

Mục tiêu: có phiên bản thư viện của dự án, model phải viết đúng API **của phiên bản đó**, với tham số hợp lệ theo chữ ký ở phiên bản đó. Kiến thức mới có thể thêm vào khi thư viện ra bản mới, nhưng không được làm hỏng kiến thức về các phiên bản cũ (bài toán continual learning).

## 2. Phương pháp

### 2.1. Knowledge base: thư viện → cặp API → chunk

```
KB
├── numpy          3 cặp API,  24 chunk
│   └── numpy.product → numpy.prod   (10 chunk)
│       ├── chunk @ 1.0     (product: active,     prod: active)
│       ├── ...
│       ├── chunk @ 1.25.0  (product: deprecated, prod: active)
│       └── chunk @ 2.0.0   (product: removed,    prod: active)
├── pandas        10 cặp API, 138 chunk
│   └── pandas.DataFrame.applymap → pandas.DataFrame.map   (17 chunk, từ 0.3.0 đến 3.0.0)
└── ...  (8 thư viện, 145 cặp API, 1.559 chunk)
```

- **Cặp API** (`mapping_id`): một API cũ và API thay thế, ví dụ `pandas.DataFrame.applymap → pandas.DataFrame.map`.
- **Chunk**: một mốc phiên bản (milestone) của cặp đó, lấy nguyên từ `migration_evolution.json`. Chunk ghi trạng thái của cả hai API (`active`, `deprecated`, `removed`, `absent`) và chữ ký hàm ở phiên bản đó.

Ví dụ chunk `pandas.DataFrame.applymap → map` ở mốc 2.1.0 (rút gọn):

```json
{"version": "2.1.0", "compared_to_version": "1.3.0",
 "api_states": [
   {"name": "pandas.DataFrame.applymap", "status": "deprecated",
    "signatures": ["pandas.DataFrame.applymap(self, func: PythonFuncType, na_action: NaAction | None=None, **kwargs)"]},
   {"name": "pandas.DataFrame.map", "status": "active",
    "signatures": ["pandas.DataFrame.map(self, func: PythonFuncType, na_action: str | None=None, **kwargs)"]}],
 "changes": [{"api": "pandas.DataFrame.applymap", "type": "deprecated", "new_value": "pandas.DataFrame.map"}, "..."]}
```

| Thư viện | Cặp API | Chunk | Mẫu code O (dùng API cũ) | Mẫu code U (dùng API mới) |
|---|---|---|---|---|
| numpy | 3 | 24 | 3.127 | 3.036 |
| pandas | 10 | 138 | 361 | 731 |
| pytorch | 21 | 170 | 8.089 | 8.991 |
| scikit-learn | 4 | 74 | 1.551 | 1.644 |
| scipy | 18 | 155 | 1.798 | 1.903 |
| seaborn | 3 | 34 | 2.123 | 1.547 |
| tensorflow | 57 | 521 | 10.065 | 5.004 |
| transformers | 29 | 443 | 160 | 263 |
| **Tổng** | **145** | **1.559** | | |

Mẫu code (`O_all.json`, `U_all.json`) **không nằm trong KB**. Chúng là code thật thu từ Sourcegraph và GitHub, chỉ dùng làm đề kiểm tra. Mỗi mẫu gắn với một cặp API.

KB chỉ ghi thêm (append-only): [`MigrationPathKB.ingest`](rag_continual/kb/store.py) thêm chunk mới và không bao giờ sửa hay xoá chunk cũ. Vì vậy thêm kiến thức về pandas 3.0 không làm mất kiến thức về pandas 1.5.

### 2.2. Tra cứu theo phiên bản

Khoá tra cứu là **(cặp API, phiên bản của dự án)**, không phải độ tương đồng văn bản.

1. [`MigrationPathKB.state(mapping_id, v)`](rag_continual/kb/store.py) lấy chunk có phiên bản **gần nhất và không mới hơn v**. Ví dụ dự án dùng pandas 1.5.1 thì lấy chunk 1.3.0.
2. [`decide`](rag_continual/kb/store.py) suy ra API nên dùng từ trạng thái của hai API:
   - API mới `active`, API cũ cũng `active`: dùng API nào cũng được (`both`).
   - API mới `active`, API cũ `deprecated`/`removed`: phải dùng API mới (`replacement`).
   - API mới chưa có, API cũ còn dùng được: phải dùng API cũ (`deprecated`).
3. [`MigrationPathKB.card`](rag_continual/kb/store.py) viết ghi chú: `in <thư viện> <v> use <chữ ký gọn của API nên dùng>`.

### 2.3. Prompt: chưa áp dụng và áp dụng

Cả hai cấu hình dùng cùng model, cùng đoạn code và cùng cách sinh (greedy). Đoạn code được cắt ngay trước tên API ([`retrieval/sites.py`](rag_continual/retrieval/sites.py)). Ví dụ thật từ dữ liệu, ở pandas 1.5.1 (cần API cũ):

**Chưa áp dụng** (`pin`, chỉ cho biết phiên bản):
```python
# Environment: pandas==1.5.1
    def test_frame_apply_dont_convert_datetime64(self):
        from pandas.tseries.offsets import BDay
        df = DataFrame({'x1': [datetime(1996, 1, 1)]})

        df = df.
```

**Áp dụng** (`path`, thêm ghi chú lấy từ chunk đúng phiên bản, đặt sát dòng đang viết):
```python
# Environment: pandas==1.5.1
    def test_frame_apply_dont_convert_datetime64(self):
        from pandas.tseries.offsets import BDay
        df = DataFrame({'x1': [datetime(1996, 1, 1)]})

        # in pandas 1.5.1 use pandas.DataFrame.applymap(self, func, na_action=None, **kwargs)
        df = df.
```

Cùng đoạn code ở pandas 2.1.0, ghi chú đổi thành `# in pandas 2.1.0 use pandas.DataFrame.map(self, func, na_action=None, **kwargs)`.

**Đối chứng "RAG phẳng"** ([`FlatKB`](rag_continual/kb/store.py), cấu hình `flat`): mỗi cặp API chỉ giữ ghi chú mới nhất, không có phiên bản, ví dụ `use pandas.DataFrame.map(...)`. Bản phát hành mới ghi đè ghi chú cũ. Đây là cách làm thông thường khi chỉ lưu tài liệu hiện hành.

Prompt được dựng trong [`generation/prompts.py`](rag_continual/generation/prompts.py). Model sinh greedy, dừng ở cuối dòng, tối đa 40 token mới; phần code giữ tối đa 800 token gần nhất ([`generation/generate.py`](rag_continual/generation/generate.py)).

### 2.4. Truy hồi

Có hai mức đánh giá:

- **Đưa đúng chunk (mức trần):** biết sẵn cặp API của mẫu, chỉ tra theo phiên bản. Mức này đo chất lượng của KB, tách khỏi lỗi truy hồi. Mọi số M1/M2 của 8 thư viện đo ở mức này.
- **Tự truy hồi** (chỉ chạy với numpy và pandas, [`retrieval/index.py`](rag_continual/retrieval/index.py)). Query là phần code phía trước lời gọi hàm.
  - `doc1`: nhúng mô tả cặp API bằng MiniLM (`all-MiniLM-L6-v2`), lấy cặp gần nhất.
  - `knn1`, `knn3`: TF-IDF trên các đoạn code khác đã biết cặp API (ngoài tập kiểm tra), bỏ phiếu theo cặp API, lấy 1 hoặc 3 cặp.
  - `draft`: cho model viết nháp, tìm tên hàm trong nháp ở KB. Chỉ khi nháp gọi API không hợp lệ ở phiên bản đó mới sinh lại kèm ghi chú.

### 2.5. Dòng continual

[`kb/timeline.py`](rag_continual/kb/timeline.py) chia thời gian thành 6 mốc (cuối 2016, 2018, 2021, 2022, 2023 và 30/06/2026). Ở mỗi mốc, KB chỉ nhận các chunk có ngày phát hành ([`kb/release_dates.json`](rag_continual/kb/release_dates.json)) trước mốc đó. Môi trường thử ở mốc t là phiên bản mới nhất có tại thời điểm đó, ví dụ pandas: 0.18.1, 0.23.0, 1.3.1, 1.5.1, 2.1.0, 3.0.0.

## 3. Cách đánh giá

**Một lượt** = 1 mẫu code × 1 phiên bản môi trường. Mỗi mẫu được thử ở nhiều phiên bản; phiên bản nào trùng giữa các mốc chỉ tính một lần. M1/M2 chỉ tính trên các lượt mà đúng một trong hai API là lựa chọn đúng.

Bộ chấm ([`evaluation/score.py`](rag_continual/evaluation/score.py)) ghép lại đầu dòng của đề (ví dụ `df = df.`) với phần model sinh ra, tìm **lời gọi đầu tiên** tới API cũ hoặc mới của cặp, rồi tra KB ở phiên bản đó:

| Kết quả | Nghĩa | Ví dụ |
|---|---|---|
| `correct` | Gọi API hợp lệ ở phiên bản đó | `np.prod(s)` ở numpy 2.0 |
| `outdated` | Gọi API cũ khi phiên bản đã có API mới | `np.product(s)` ở numpy 2.0 |
| `premature` | Gọi API mới khi phiên bản chưa có nó | `df.map(str)` ở pandas 1.5.1 |
| `none` | Không gọi API nào của cặp | Model viết hàm khác |

Hai chỉ số chính:

- **M1, đúng API + tham số (↑):** tỉ lệ lượt có kết quả `correct`, tham số khớp được với chữ ký của API ở phiên bản đó ([`evaluation/api_match.py`](rag_continual/evaluation/api_match.py), hàm `bind`), và model không chép nguyên chữ ký từ ghi chú ([`evaluation/copied.py`](rag_continual/evaluation/copied.py)). Mẫu số là mọi lượt, kể cả `none`.
- **M2, gọi API lỗi thời (↓):** số lượt có kết quả `outdated`, kèm tỉ lệ % trên tổng số lượt.

Với numpy và pandas còn có M3–M10 ([`evaluation/compare.py`](rag_continual/evaluation/compare.py)):

| | Chỉ số | Cách tính |
|---|---|---|
| M3 | Gọi API chưa tồn tại | Tỉ lệ `premature` |
| M4 | Không gọi API đích | Tỉ lệ `none` |
| M5 | Xác suất nghiêng về API đúng | Log-xác suất của tên API đúng (kèm dấu ngoặc mở) lớn hơn tên API sai, tại vị trí gọi |
| M6, M7 | Sửa ca sai, làm hỏng ca đúng | So từng lượt trước và sau khi áp dụng |
| M8, M9 | ACC cuối, BWT | Chỉ số continual tính trên M5 qua 6 mốc. BWT âm nghĩa là quên |
| M10 | Đổi dòng không liên quan | Ở vị trí không cần API nào trong KB, tỉ lệ dòng sinh ra bị đổi so với khi không áp dụng |

Khoảng tin cậy 95%: bootstrap 2.000 lần theo mẫu code (một mẫu góp nhiều phiên bản).

Bộ chấm được kiểm thử bằng [`evaluation/test_score.py`](rag_continual/evaluation/test_score.py) (331/331 mẫu numpy/pandas) và [`evaluation/test_original.py`](rag_continual/evaluation/test_original.py): ghép code gốc vào chỗ cắt thì mẫu O phải ra `outdated`, mẫu U phải ra `correct` (1.785/1.785 dòng đúng ở 6 thư viện còn lại).

## 4. Kết quả

### 4.1. numpy và pandas, đủ chỉ số

331 mẫu code, 13 cặp API, 1.013 lượt. Chạy trên RTX 4060 Laptop 8 GB, fp16 ([`rag_continual/results/KET_QUA.md`](rag_continual/results/KET_QUA.md)). Với DeepSeek, lần chạy lại trên Kaggle cho M1 gần như trùng (30,0 → 82,2), xem [`thu_nghiem/ket_qua_rag/KET_QUA.md`](rag_continual/thu_nghiem/ket_qua_rag/KET_QUA.md).

| Chỉ số (%) | DeepSeek: chưa áp dụng | DeepSeek: áp dụng | Qwen: chưa áp dụng | Qwen: áp dụng |
|---|---|---|---|---|
| M1 đúng API + tham số ↑ | 30,1 | **82,1** | 17,2 | **51,4** |
| M2 gọi API lỗi thời ↓ | 16,1 | **4,8** | 13,9 | **6,5** |
| M5 xác suất nghiêng về API đúng ↑ | 69,4 | **93,3** | 65,4 | **81,5** |

So với RAG phẳng, M1 theo nhóm:

| Nhóm | Model | Chưa áp dụng | RAG phẳng | RAG migration path |
|---|---|---|---|---|
| Cần API mới (864 lượt) | DeepSeek | 31,4 | 83,7 | 81,0 |
| Cần API cũ (149 lượt) | DeepSeek | 22,8 | 20,8 | **88,6** |
| Cần API mới | Qwen | 16,8 | 48,8 | 48,3 |
| Cần API cũ | Qwen | 19,5 | 16,1 | **69,8** |

Continual qua 6 mốc (tính trên M5):

| Cách làm | DeepSeek ACC | DeepSeek BWT | Qwen ACC | Qwen BWT |
|---|---|---|---|---|
| Không áp dụng (model đóng băng) | 69,6 | 0,0 | 73,0 | 0,0 |
| RAG phẳng | 77,8 | **−11,0** | 75,5 | **−9,5** |
| RAG migration path | **95,6** | 0,0 | **87,1** | 0,0 |

Khi dự án cần API mới, RAG phẳng và migration path ngang nhau. Khác biệt nằm ở dự án còn dùng phiên bản cũ: RAG phẳng luôn bảo dùng API mới nhất nên làm hỏng các dự án đó (BWT âm), còn migration path tra đúng phiên bản. BWT = 0 là hệ quả của thiết kế (KB chỉ ghi thêm, tra theo phiên bản).

Khi phải tự truy hồi (DeepSeek, M1 %): `doc1` 48,7; `knn1` 51,8; `knn3` 61,5; `draft` 41,6 (so với 30,1 khi chưa áp dụng). `knn` đổi tới 78–95% số dòng ở vị trí không liên quan (M10), vì luôn chèn một ghi chú. `draft` chỉ đổi 1,0%, M7 = 0, nhưng M1 thấp hơn.

### 4.2. Cả 8 thư viện, M1 và M2

Chạy trên Kaggle (2 × T4). Đã bỏ 1.615 lượt (18%) bị lỗi "khoá module" (xem [mục 5](#5-hạn-chế-đã-biết)). Bảng tạo bằng [`evaluation/tong_hop_8.py`](rag_continual/evaluation/tong_hop_8.py).

| Thư viện | Lượt | DeepSeek M1 | DeepSeek M2 | Qwen M1 | Qwen M2 |
|---|---|---|---|---|---|
| numpy | 180 | 38,9 → **83,3** | 2 → 0 | 14,4 → 36,7 | 2 → 0 |
| pandas | 833 | 28,1 → **82,0** | 162 → 49 | 20,3 → 61,0 | 146 → 49 |
| pytorch | 2.356 | 40,8 → **74,3** | 271 → 17 | 9,4 → 15,7 | 657 → 545 |
| scikit-learn | 211 | 51,7 → 58,8 \* | 20 → 0 | 7,6 → 3,8 \* | 0 → 0 |
| scipy | 1.350 | 30,5 → **73,2** | 74 → 27 | 6,7 → 21,7 | 8 → 1 |
| seaborn | 300 | 30,3 → **92,0** | 4 → 0 | 0 → 0 | 0 → 0 |
| tensorflow | 1.970 | 37,0 → **68,2** | 105 → 26 | 9,1 → 18,0 | 32 → 1 |
| transformers | 168 | 4,8 → **90,5** | 6 → 3 | 4,2 → 36,9 | 12 → 6 |
| **Tất cả** | **7.368** | **35,5 → 74,2** | **644 → 122** | **9,6 → 22,6** | **857 → 602** |

M1 tính bằng % (chưa áp dụng → áp dụng); M2 là số lượt. \* CI 95% chứa 0; scikit-learn chỉ có 41 mẫu code. Nếu tính cả các lượt bị khoá module, DeepSeek đạt 29,1 → 61,0 và M2 1.083 → 695.

Nhận xét:

- DeepSeek cải thiện rõ ở 7/8 thư viện. Nhóm cần API cũ tăng mạnh ở pandas (22,8 → 88,6), seaborn (1,7 → 78,3), transformers (4,8 → 88,1), scipy (45,9 → 78,1).
- Nhóm cần API cũ của tensorflow chỉ đạt 10,5 → 21,0. Model hay viết một API khác cũng hợp lệ, ví dụ `compat.v1.global_variables()` thay vì `compat.v1.all_variables()`; bộ chấm tính các trường hợp này là `none`.
- Ở pytorch và scikit-learn, 14–23% lượt áp dụng gọi đúng API nhưng sai tham số hoặc chép nguyên chữ ký từ ghi chú.
- Ở 6 thư viện ngoài numpy và pandas, Qwen không gọi API đích ở 57–100% số lượt dù đã áp dụng (seaborn 100%). Ghi chú gần như không đổi được hành vi này.

Kết quả thô từng lượt và code sinh ra ở [`thu_nghiem/ket_qua_m1m2/m1m2/`](rag_continual/thu_nghiem/ket_qua_m1m2/m1m2/): `code_<model>.csv` có code trước và sau khi áp dụng cạnh nhau.

## 5. Hạn chế đã biết

- **Lỗi "khoá module" ở đề (1.615/8.983 lượt).** Với cặp API chỉ đổi module (ví dụ `scipy.misc.comb → scipy.special.comb`, `tf.compat.v1.* → tf.*`), đề cắt ngay trước tên hàm nên đã chứa sẵn module, ví dụ `scipy.misc.`. Model không thể viết đúng API cần dùng. Số lượt bị ảnh hưởng: tensorflow 1.121, scipy 322, pytorch 137, scikit-learn 35; 4 thư viện còn lại không bị. [`evaluation/tong_hop_8.py`](rag_continual/evaluation/tong_hop_8.py) phát hiện và bỏ các lượt này khi tổng hợp. Cách sửa (chưa làm): với các cặp này, cắt đề trước cả đường dẫn module rồi chạy lại.
- **Qwen cho kết quả khác nhau giữa các máy.** Sinh lại 120 mẫu Kaggle trên máy cá nhân: DeepSeek khớp 117/120, Qwen chỉ khớp 72/120, ở cả fp16 lẫn fp32. Hai bên dùng cùng bản model trên Hugging Face, cùng transformers và tokenizers; chỉ khác bản PyTorch. Chưa rõ nguyên nhân. [`generation/smoke_test.py`](rag_continual/generation/smoke_test.py) so log-xác suất với giá trị chuẩn để phát hiện việc này.
- **Mức trần.** Số M1/M2 của 8 thư viện giả định truy hồi đúng chunk. Khi tự truy hồi (chỉ đo với numpy và pandas), M1 thấp hơn nhiều (mục 4.1).
- **Chấm tĩnh.** Chấm bằng tên API và việc khớp tham số với chữ ký, chưa chạy code.
- **Dữ liệu.** Nhóm cần API cũ ở numpy/pandas chỉ gồm `applymap` và `Styler.render` (59 mẫu code). Ít nhất 4/13 mẫu `DataFrame.select` là code Polars hoặc Spark chứ không phải pandas. `DataFrame.items` và `Series.items` trước 0.21 đã được đính chính trong [`kb/corrections.json`](rag_continual/kb/corrections.json), không sửa dữ liệu gốc. Đối chiếu KB với `api_source_tracks.json` ([`evaluation/audit_kb.py`](rag_continual/evaluation/audit_kb.py)) ở 6 thư viện mới thêm thấy lệch 93 chỗ, dồn ở 6 API (pytorch: `torch.linalg.norm`, `qr`, `torch.triangular_solve`; scipy: `scipy.special.betainc`, `scipy.stats.itemfreq`; transformers: `LayoutLMv2ImageProcessor`); numpy và pandas không lệch.
- **Bản chạy Kaggle numpy/pandas** (`thu_nghiem/ket_qua_rag/`) dùng bản code trước khi sửa cách tính M5. M5, M8, M9 ở đó theo công thức cũ; số ở mục 4.1 đã tính lại.

## 6. Cài đặt

Cần Python ≥ 3.10, GPU NVIDIA khoảng 8 GB (đã chạy trên RTX 4060 Laptop 8 GB và Kaggle T4). Hai model được tải về `rag_continual/.cache/models/` (khoảng 5,5 GB).

```bash
git clone https://github.com/hankleadngoo/rag-migration-path.git
cd rag-migration-path
# Cài PyTorch có CUDA theo hướng dẫn ở https://pytorch.org (máy tham chiếu: torch 2.7.1+cu118)
pip install -r requirements.txt
```

Phiên bản đã dùng: transformers 4.57.1, tokenizers 0.22.1, huggingface_hub 0.34.3, sentence-transformers 5.2.3, scikit-learn 1.7.1, numpy 2.3.4. Phải dùng đúng transformers và tokenizers để sinh ra cùng kết quả.

Mọi lệnh dưới đây chạy trong thư mục `rag_continual/`. Trên Windows nên thêm `-X utf8` (hoặc đặt `PYTHONUTF8=1`) vì log có tiếng Việt.

Code ghi cache và file tạm vào `rag_continual/.cache/` (biến `HF_HOME`, `TMP` được đặt trong [`common.py`](rag_continual/common.py)).

## 7. Chạy lại trên máy

### Biến môi trường

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `RAG_LIBS` | `numpy,pandas` | Thư viện cần chạy, cách nhau bằng dấu phẩy; `all` là cả 8 |
| `RAG_RESULTS` | `results` | Thư mục ghi kết quả (tính từ `rag_continual/`). Thư mục mới thì sinh lại từ đầu |
| `RAG_PER_MAPPING` | `15` | Số mẫu code tối đa cho mỗi cặp API, mỗi phía O/U (chỉ `run_m1m2.py`) |
| `RAG_DTYPE` | `float16` | `float32` nếu `smoke_test.py` báo lệch (mã thoát 3) |

### Bước 0: tải model, kiểm thử

```bash
cd rag_continual
python -X utf8 generation/download_models.py                  # deepseek-1.3b và qwen-1.5b
python -X utf8 evaluation/test_score.py                       # bộ chấm trên 331 mẫu numpy/pandas
RAG_LIBS=all python -X utf8 evaluation/test_original.py       # code gốc: O -> outdated, U -> correct
python -X utf8 generation/smoke_test.py deepseek-1.3b qwen-1.5b   # so log-xác suất với máy tham chiếu
```

### Bước 1: thí nghiệm đầy đủ trên numpy + pandas (M1–M10)

PowerShell, một lệnh ([`run_all.ps1`](rag_continual/run_all.ps1)); kết quả ở `results_chay_lai/`, không đè `results/`:

```powershell
cd rag_continual
.\run_all.ps1                                  # cả hai model
.\run_all.ps1 -Out results_lan2 -Models deepseek-1.3b
```

Hoặc từng bước (bash):

```bash
cd rag_continual
export PYTHONUTF8=1 RAG_RESULTS=results_chay_lai
python evaluation/test_score.py
python run_experiment.py deepseek-1.3b qwen-1.5b       # E1 xác suất, E2 sinh code, E3 tự truy hồi, E4 vị trí không liên quan
mkdir -p results_chay_lai && python evaluation/report.py deepseek-1.3b qwen-1.5b > results_chay_lai/bang_chi_tiet.md
python evaluation/compare.py                           # -> results_chay_lai/KET_QUA.md
python evaluation/export_code.py                       # -> results_chay_lai/so_sanh/ (metrics.csv, code_<model>.csv/.html)
```

Bị ngắt giữa chừng thì chạy lại đúng lệnh đó: các mẫu đã sinh được đọc lại từ `<RAG_RESULTS>/generations/`. Mở `so_sanh/code_<model>.html` bằng trình duyệt để xem code hai bên cạnh nhau, có bộ lọc.

### Bước 2: M1, M2 trên các thư viện còn lại

```bash
cd rag_continual
export PYTHONUTF8=1 RAG_LIBS=pytorch,scikit-learn,scipy,seaborn,tensorflow,transformers RAG_RESULTS=results_m1m2
python run_m1m2.py deepseek-1.3b
python run_m1m2.py qwen-1.5b
python evaluation/report_m1m2.py         # -> results_m1m2/m1m2/KET_QUA_M1_M2.md, tong_hop.csv, theo_cap_api.csv, theo_chunk.csv, code_<model>.csv
```

Với mặc định 15 mẫu mỗi phía cho mỗi cặp API, mỗi model có khoảng 19.000 lượt sinh. Đặt `RAG_PER_MAPPING=3` để chạy thử nhanh.

### Bước 3: tổng hợp 8 thư viện

```bash
python -X utf8 evaluation/tong_hop_8.py                  # đọc thu_nghiem/ket_qua_rag và thu_nghiem/ket_qua_m1m2
python -X utf8 evaluation/tong_hop_8.py --kq <thư mục khác> --out <file .md>
```

Thư mục `--kq` cần có `ket_qua_rag/<model>/generation.jsonl` (numpy, pandas) và `ket_qua_m1m2/m1m2/<model>/<lib>.jsonl` (6 thư viện còn lại), đúng như hai file zip kết quả của Kaggle sau khi giải nén.

### Kiểm tra KB với nguồn

```bash
RAG_LIBS=all python -X utf8 evaluation/audit_kb.py              # so mọi bản phát hành với migration_path/<lib>/api_source_tracks.json
RAG_LIBS=all python -X utf8 evaluation/audit_kb.py --original   # bỏ kb/corrections.json
```

## 8. Chạy trên Kaggle

Hướng dẫn chi tiết ở [`rag_continual/kaggle/HUONG_DAN.md`](rag_continual/kaggle/HUONG_DAN.md). Repo không kèm file zip; tạo zip từ code và dữ liệu trong repo:

```bash
cd rag_continual
python -X utf8 kaggle/make_bundle.py                                  # numpy + pandas -> kaggle/rag_kaggle.zip  (dùng với rag_kaggle.ipynb)
python -X utf8 kaggle/make_bundle.py --libs rest --out rag_m1m2.zip   # 6 thư viện còn lại -> kaggle/rag_m1m2.zip (dùng với rag_m1m2.ipynb)
```

Tải zip lên làm Kaggle Dataset, import notebook tương ứng, chọn **GPU T4 x2** (không dùng P100, PyTorch mới không còn hỗ trợ) và bật **Internet**. Notebook tự cài đúng phiên bản thư viện, kiểm thử bộ chấm, chạy mỗi model trên một GPU, và tự chuyển sang fp32 nếu bước thử nhanh báo lệch.

## 9. Cấu trúc thư mục

```
rag-migration-path/
├── dataset/data/<lib>/          dữ liệu đầu vào
│   ├── migration_evolution.json   các cặp API và chuỗi chunk của từng cặp (nguồn của KB)
│   ├── O_all.json                 mẫu code dùng API cũ
│   └── U_all.json                 mẫu code dùng API mới
├── migration_path/<lib>/
│   ├── migration_evolution.json   giống hệt bản trong dataset/data
│   └── api_source_tracks.json     bằng chứng từ mã nguồn thư viện (commit, file, dòng, chữ ký), chỉ dùng cho audit_kb.py
└── rag_continual/               code
    ├── common.py                  đường dẫn, biến môi trường, đọc dữ liệu, so phiên bản
    ├── kb/                        store.py (MigrationPathKB, FlatKB), timeline.py (6 mốc), corrections.json, release_dates.json
    ├── retrieval/                 data.py (chọn mẫu kiểm tra), sites.py (cắt đề), index.py (doc, knn, draft)
    ├── generation/                generate.py (sinh, log-xác suất, cache), prompts.py, download_models.py, smoke_test.py
    ├── evaluation/                score.py (bộ chấm), api_match.py, copied.py, compare.py, report*.py, export_code.py, tong_hop_8.py, kiểm thử
    ├── run_experiment.py          thí nghiệm đầy đủ E1–E4 (numpy, pandas)
    ├── run_m1m2.py                M1, M2 cho các thư viện trong RAG_LIBS
    ├── run_prompt_dev.py          chọn kiểu ghi chú và vị trí đặt trên tập dev
    ├── run_pilot.py               chạy thử nhỏ ban đầu
    ├── run_all.ps1                chạy lại bước 1 trên Windows
    ├── kaggle/                    notebook, make_bundle.py, HUONG_DAN.md
    ├── results/                   kết quả trên máy (numpy, pandas); truoc_ra_soat/ là bản trước khi sửa M5
    ├── thu_nghiem/                kết quả Kaggle: ket_qua_rag (numpy, pandas), ket_qua_m1m2 (6 thư viện), TONG_HOP_8_THU_VIEN.md
    └── bao_cao/                   báo cáo Word
```

## 10. Định dạng dữ liệu

**`migration_evolution.json`**: danh sách cặp API.

```
mapping_id, library, seed {deprecated_api, replacement_api}, deprecated_version,
milestones: [ {version, compared_to_version,
               api_states: [{name, status, call_syntax, signatures}],
               changes:    [{api, type, parameter, old_value, new_value, from_version, source, ...}]} ]
```

`status` là một trong `active`, `deprecated`, `removed`, `absent`. Một số API không có chữ ký Python mà dùng `call_syntax`, ví dụ indexer `DataFrame.loc` (`forms`) hay ufunc của scipy (`form`).

**`O_all.json` / `U_all.json`**: danh sách mẫu code. Các trường được dùng:

| Trường | Nội dung |
|---|---|
| `function` | Toàn bộ hàm chứa lời gọi |
| `probing input` | Phần đầu của hàm, trước lời gọi |
| `deprecated api`, `replacement api` | Cặp API mà mẫu thuộc về |
| `api_call`, `reference` | Lời gọi gốc và dòng chứa nó |
| `alias dict` | Bí danh import, ví dụ `np.prod → numpy.prod` |
| `versions` | Các phiên bản liên quan |
| `source` | `sourcegraph` hoặc `github_search` |

Mẫu code là code công khai thu từ Sourcegraph và GitHub; bản quyền của từng đoạn code thuộc về tác giả gốc. Chỉ dùng cho nghiên cứu.

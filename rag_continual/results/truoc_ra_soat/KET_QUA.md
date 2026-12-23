# Kết quả: RAG theo migration path trên numpy và pandas

**Không áp dụng** = model chỉ được cho biết phiên bản thư viện (`# Environment: pandas==2.1.0`).
**Có áp dụng** = thêm một dòng ghi chú lấy từ KB migration path, đã tra theo đúng phiên bản đó.
Hai bên dùng cùng model, cùng đoạn code, cùng cách sinh (greedy).

Dữ liệu: 331 mẫu code từ `O_all`/`U_all`, 13 cặp API (3 numpy, 10 pandas), 6 mốc môi trường.
Mỗi mẫu được thử ở nhiều phiên bản. Các bảng tính trên 1013 lượt mà đúng một trong hai API là lựa chọn đúng.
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

| Môi trường | Không áp dụng (sai) | Có áp dụng (đúng) |
|---|---|---|
| numpy 1.25.0 | `cumproduct(1 + optimalF * ret_sim) - 1))` | `cumprod(1 + optimalF * ret_sim) - 1))` |
| pandas 2.1.0 | `applymap(lambda x: x*2 if pd.notnull(x) else pd.NA, na_actio` | `map(lambda x: x if x > 0 else pd.NA, na_action='ignore'),` |
| pandas 2.1.0 | `first()` | `loc[1:3]` |
| pandas 1.5.1 | `iteritems():` | `items():` |
| pandas 2.1.0 | `last(), psdf.last())` | `loc[2], psdf.last())` |
| pandas 0.18.1 | `pad()` | `ffill()` |


## DeepSeek-Coder-1.3B

### Không áp dụng và có áp dụng idea (truy hồi đúng thẻ KB)

| Metric (%) | Không áp dụng | Có áp dụng | Chênh lệch, điểm % [CI 95%] |
|---|---|---|---|
| M1. Đúng API + tham số ↑ | 30.1 | 81.4 | +51.3 [+46.0; +56.5] |
| M2. Gọi API lỗi thời ↓ | 16.1 | 4.7 | -11.4 [-15.1; -7.7] |
| M3. Gọi API chưa tồn tại ↓ | 1.1 | 0.0 | -1.1 [-2.4; -0.1] |
| M4. Không gọi API đích ↓ | 52.3 | 12.2 | -40.1 [-45.8; -34.6] |
| M5. Xác suất nghiêng về API đúng ↑ | 67.6 | 96.1 | +28.4 [+24.0; +33.1] |

M6. Trong 174 ca model vốn gọi sai, idea sửa được **72.4%**. M7. Trong 309 ca vốn đúng, idea làm hỏng **2.3%**.

### M1 theo nhóm (%)

| Nhóm | Số lượt | Không áp dụng | RAG phẳng (đối chứng) | RAG migration path |
|---|---|---|---|---|
| numpy | 180 | 38.9 | 88.3 | 83.3 |
| pandas | 833 | 28.2 | 71.2 | 81.0 |
| Cần API mới | 864 | 31.4 | 83.4 | 80.2 |
| Cần API cũ | 149 | 22.8 | 20.8 | 88.6 |

### M1 theo cặp API (%)

| Cặp API | Số lượt | Không áp dụng | Có áp dụng |
|---|---|---|---|
| `numpy.alltrue` → `all` | 60 | 20.0 | 85.0 |
| `numpy.cumproduct` → `cumprod` | 60 | 43.3 | 81.7 |
| `numpy.product` → `prod` | 60 | 53.3 | 83.3 |
| `pandas.DataFrame.applymap` → `map` | 180 | 12.2 | 71.1 |
| `pandas.DataFrame.first` → `loc` | 48 | 41.7 | 100.0 |
| `pandas.DataFrame.iteritems` → `items` | 90 | 45.6 | 75.6 |
| `pandas.DataFrame.last` → `loc` | 38 | 21.1 | 94.7 |
| `pandas.DataFrame.pad` → `ffill` | 84 | 21.4 | 73.8 |
| `pandas.DataFrame.select` → `loc` | 65 | 15.4 | 84.6 |
| `pandas.DataFrame.swapaxes` → `transpose` | 58 | 13.8 | 55.2 |
| `pandas.Series.iteritems` → `items` | 90 | 65.6 | 93.3 |
| `pandas.Series.pad` → `ffill` | 64 | 37.5 | 95.3 |
| `pandas.io.formats.style.Styler.render` → `to_html` | 116 | 21.6 | 87.1 |

### Continual learning qua 6 mốc 2016–2026 (tính trên M5)

| Cách làm | M8. ACC trung bình cuối (%) | M9. BWT, điểm % (âm = quên) |
|---|---|---|
| Không áp dụng (model đóng băng) | 66.8 | 0.0 |
| RAG phẳng | 78.7 | -9.7 |
| RAG migration path | 97.6 | +0.0 |

### Khi RAG phải tự truy hồi (%)

| Cách truy hồi | M1 ↑ | Gọi sai phiên bản (M2+M3) ↓ | M6 sửa ca sai ↑ | M7 hỏng ca đúng ↓ | M10 đổi dòng không liên quan ↓ |
|---|---|---|---|---|---|
| Không áp dụng | 30.1 | 17.2 | – | – | 0.0 |
| Nhúng tài liệu KB, top-1 | 48.5 | 9.4 | 47.1 | 21.7 | – |
| Code tương tự, top-1 | 52.0 | 8.6 | 36.2 | 13.6 | 76.6 |
| Code tương tự, top-3 | 61.6 | 7.7 | 40.8 | 8.1 | 94.9 |
| Viết nháp → tra KB → sửa | 42.0 | 3.9 | 70.1 | 0.0 | 1.0 |

## Qwen2.5-Coder-1.5B

### Không áp dụng và có áp dụng idea (truy hồi đúng thẻ KB)

| Metric (%) | Không áp dụng | Có áp dụng | Chênh lệch, điểm % [CI 95%] |
|---|---|---|---|
| M1. Đúng API + tham số ↑ | 17.2 | 53.3 | +36.1 [+30.8; +41.7] |
| M2. Gọi API lỗi thời ↓ | 13.9 | 6.6 | -7.3 [-10.6; -4.4] |
| M3. Gọi API chưa tồn tại ↓ | 0.6 | 0.2 | -0.4 [-0.8; -0.1] |
| M4. Không gọi API đích ↓ | 68.3 | 33.4 | -34.9 [-40.7; -28.9] |
| M5. Xác suất nghiêng về API đúng ↑ | 66.1 | 82.8 | +16.7 [+13.1; +20.5] |

M6. Trong 147 ca model vốn gọi sai, idea sửa được **40.8%**. M7. Trong 174 ca vốn đúng, idea làm hỏng **8.0%**.

### M1 theo nhóm (%)

| Nhóm | Số lượt | Không áp dụng | RAG phẳng (đối chứng) | RAG migration path |
|---|---|---|---|---|
| numpy | 180 | 12.8 | 37.8 | 37.8 |
| pandas | 833 | 18.1 | 45.6 | 56.7 |
| Cần API mới | 864 | 16.8 | 49.1 | 50.5 |
| Cần API cũ | 149 | 19.5 | 16.1 | 69.8 |

### M1 theo cặp API (%)

| Cặp API | Số lượt | Không áp dụng | Có áp dụng |
|---|---|---|---|
| `numpy.alltrue` → `all` | 60 | 0.0 | 10.0 |
| `numpy.cumproduct` → `cumprod` | 60 | 3.3 | 33.3 |
| `numpy.product` → `prod` | 60 | 35.0 | 70.0 |
| `pandas.DataFrame.applymap` → `map` | 180 | 15.6 | 53.3 |
| `pandas.DataFrame.first` → `loc` | 48 | 20.8 | 64.6 |
| `pandas.DataFrame.iteritems` → `items` | 90 | 21.1 | 30.0 |
| `pandas.DataFrame.last` → `loc` | 38 | 5.3 | 34.2 |
| `pandas.DataFrame.pad` → `ffill` | 84 | 14.3 | 54.8 |
| `pandas.DataFrame.select` → `loc` | 65 | 20.0 | 64.6 |
| `pandas.DataFrame.swapaxes` → `transpose` | 58 | 17.2 | 91.4 |
| `pandas.Series.iteritems` → `items` | 90 | 24.4 | 61.1 |
| `pandas.Series.pad` → `ffill` | 64 | 18.8 | 48.4 |
| `pandas.io.formats.style.Styler.render` → `to_html` | 116 | 19.8 | 67.2 |

### Continual learning qua 6 mốc 2016–2026 (tính trên M5)

| Cách làm | M8. ACC trung bình cuối (%) | M9. BWT, điểm % (âm = quên) |
|---|---|---|
| Không áp dụng (model đóng băng) | 73.1 | 0.0 |
| RAG phẳng | 73.5 | -11.5 |
| RAG migration path | 87.9 | +0.0 |

### Khi RAG phải tự truy hồi (%)

| Cách truy hồi | M1 ↑ | Gọi sai phiên bản (M2+M3) ↓ | M6 sửa ca sai ↑ | M7 hỏng ca đúng ↓ | M10 đổi dòng không liên quan ↓ |
|---|---|---|---|---|---|
| Không áp dụng | 17.2 | 14.5 | – | – | 0.0 |
| Nhúng tài liệu KB, top-1 | 32.3 | 7.4 | 31.3 | 23.0 | – |
| Code tương tự, top-1 | 35.6 | 9.2 | 26.5 | 16.7 | 87.8 |
| Code tương tự, top-3 | 35.3 | 7.3 | 44.9 | 16.1 | 96.3 |
| Viết nháp → tra KB → sửa | 21.5 | 7.2 | 34.0 | 0.0 | 2.0 |

## Giới hạn

- Chấm bằng phân tích tĩnh (tên API, tham số), chưa chạy code.
- Nhóm "Cần API cũ" chỉ gồm `applymap` và `Styler.render` (59 mẫu code).
- BWT = 0 của migration path là hệ quả của thiết kế: KB chỉ ghi thêm và tra theo phiên bản.
- Các bảng "truy hồi đúng thẻ KB" là mức trần. Mức thực tế xem bảng tự truy hồi.
- `DataFrame.items` và `Series.items` trước 0.21 đã được đính chính (`kb/corrections.json`).

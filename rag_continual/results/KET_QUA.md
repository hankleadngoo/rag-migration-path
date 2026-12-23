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
| pandas 2.1.0 | `first()` | `loc[ds_df.first()]` |
| pandas 1.5.1 | `iteritems():` | `items():` |
| pandas 2.1.0 | `last(), psdf.last())` | `loc[index[0]], psdf.last(1))` |
| pandas 0.18.1 | `pad()` | `ffill()` |


## DeepSeek-Coder-1.3B

### Không áp dụng và có áp dụng idea (truy hồi đúng thẻ KB)

| Metric (%) | Không áp dụng | Có áp dụng | Chênh lệch, điểm % [CI 95%] |
|---|---|---|---|
| M1. Đúng API + tham số ↑ | 30.1 | 82.1 | +52.0 [+46.7; +57.0] |
| M2. Gọi API lỗi thời ↓ | 16.1 | 4.8 | -11.3 [-15.0; -7.6] |
| M3. Gọi API chưa tồn tại ↓ | 1.1 | 0.0 | -1.1 [-2.4; -0.1] |
| M4. Không gọi API đích ↓ | 52.3 | 11.1 | -41.3 [-46.9; -35.8] |
| M5. Xác suất nghiêng về API đúng ↑ | 69.4 | 93.3 | +23.9 [+19.3; +28.5] |

M6. Trong 174 ca model vốn gọi sai, idea sửa được **71.8%**. M7. Trong 309 ca vốn đúng, idea làm hỏng **2.3%**.

### M1 theo nhóm (%)

| Nhóm | Số lượt | Không áp dụng | RAG phẳng (đối chứng) | RAG migration path |
|---|---|---|---|---|
| numpy | 180 | 38.9 | 88.3 | 83.3 |
| pandas | 833 | 28.2 | 71.4 | 81.9 |
| Cần API mới | 864 | 31.4 | 83.7 | 81.0 |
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
| `pandas.DataFrame.last` → `loc` | 38 | 21.1 | 100.0 |
| `pandas.DataFrame.pad` → `ffill` | 84 | 21.4 | 72.6 |
| `pandas.DataFrame.select` → `loc` | 65 | 15.4 | 100.0 |
| `pandas.DataFrame.swapaxes` → `transpose` | 58 | 13.8 | 55.2 |
| `pandas.Series.iteritems` → `items` | 90 | 65.6 | 93.3 |
| `pandas.Series.pad` → `ffill` | 64 | 37.5 | 95.3 |
| `pandas.io.formats.style.Styler.render` → `to_html` | 116 | 21.6 | 83.6 |

### Continual learning qua 6 mốc 2016–2026 (tính trên M5)

| Cách làm | M8. ACC trung bình cuối (%) | M9. BWT, điểm % (âm = quên) |
|---|---|---|
| Không áp dụng (model đóng băng) | 69.6 | 0.0 |
| RAG phẳng | 77.8 | -11.0 |
| RAG migration path | 95.6 | +0.0 |

### Khi RAG phải tự truy hồi (%)

| Cách truy hồi | M1 ↑ | Gọi sai phiên bản (M2+M3) ↓ | M6 sửa ca sai ↑ | M7 hỏng ca đúng ↓ | M10 đổi dòng không liên quan ↓ |
|---|---|---|---|---|---|
| Không áp dụng | 30.1 | 17.2 | – | – | 0.0 |
| Nhúng tài liệu KB, top-1 | 48.7 | 9.5 | 46.6 | 20.7 | – |
| Code tương tự, top-1 | 51.8 | 8.4 | 35.6 | 13.3 | 77.6 |
| Code tương tự, top-3 | 61.5 | 7.2 | 40.2 | 9.1 | 95.3 |
| Viết nháp → tra KB → sửa | 41.6 | 4.0 | 69.5 | 0.0 | 1.0 |

## Qwen2.5-Coder-1.5B

### Không áp dụng và có áp dụng idea (truy hồi đúng thẻ KB)

| Metric (%) | Không áp dụng | Có áp dụng | Chênh lệch, điểm % [CI 95%] |
|---|---|---|---|
| M1. Đúng API + tham số ↑ | 17.2 | 51.4 | +34.3 [+28.8; +40.0] |
| M2. Gọi API lỗi thời ↓ | 13.9 | 6.5 | -7.4 [-10.7; -4.5] |
| M3. Gọi API chưa tồn tại ↓ | 0.6 | 0.2 | -0.4 [-0.8; -0.1] |
| M4. Không gọi API đích ↓ | 68.3 | 33.9 | -34.5 [-40.3; -28.4] |
| M5. Xác suất nghiêng về API đúng ↑ | 65.4 | 81.5 | +16.1 [+12.6; +19.8] |

M6. Trong 147 ca model vốn gọi sai, idea sửa được **40.8%**. M7. Trong 174 ca vốn đúng, idea làm hỏng **8.0%**.

### M1 theo nhóm (%)

| Nhóm | Số lượt | Không áp dụng | RAG phẳng (đối chứng) | RAG migration path |
|---|---|---|---|---|
| numpy | 180 | 12.8 | 37.8 | 37.8 |
| pandas | 833 | 18.1 | 45.4 | 54.4 |
| Cần API mới | 864 | 16.8 | 48.8 | 48.3 |
| Cần API cũ | 149 | 19.5 | 16.1 | 69.8 |

### M1 theo cặp API (%)

| Cặp API | Số lượt | Không áp dụng | Có áp dụng |
|---|---|---|---|
| `numpy.alltrue` → `all` | 60 | 0.0 | 10.0 |
| `numpy.cumproduct` → `cumprod` | 60 | 3.3 | 33.3 |
| `numpy.product` → `prod` | 60 | 35.0 | 70.0 |
| `pandas.DataFrame.applymap` → `map` | 180 | 15.6 | 55.6 |
| `pandas.DataFrame.first` → `loc` | 48 | 20.8 | 66.7 |
| `pandas.DataFrame.iteritems` → `items` | 90 | 21.1 | 30.0 |
| `pandas.DataFrame.last` → `loc` | 38 | 5.3 | 23.7 |
| `pandas.DataFrame.pad` → `ffill` | 84 | 14.3 | 57.1 |
| `pandas.DataFrame.select` → `loc` | 65 | 20.0 | 61.5 |
| `pandas.DataFrame.swapaxes` → `transpose` | 58 | 17.2 | 91.4 |
| `pandas.Series.iteritems` → `items` | 90 | 24.4 | 61.1 |
| `pandas.Series.pad` → `ffill` | 64 | 18.8 | 48.4 |
| `pandas.io.formats.style.Styler.render` → `to_html` | 116 | 19.8 | 50.0 |

### Continual learning qua 6 mốc 2016–2026 (tính trên M5)

| Cách làm | M8. ACC trung bình cuối (%) | M9. BWT, điểm % (âm = quên) |
|---|---|---|
| Không áp dụng (model đóng băng) | 73.0 | 0.0 |
| RAG phẳng | 75.5 | -9.5 |
| RAG migration path | 87.1 | +0.0 |

### Khi RAG phải tự truy hồi (%)

| Cách truy hồi | M1 ↑ | Gọi sai phiên bản (M2+M3) ↓ | M6 sửa ca sai ↑ | M7 hỏng ca đúng ↓ | M10 đổi dòng không liên quan ↓ |
|---|---|---|---|---|---|
| Không áp dụng | 17.2 | 14.5 | – | – | 0.0 |
| Nhúng tài liệu KB, top-1 | 30.2 | 7.3 | 29.3 | 23.0 | – |
| Code tương tự, top-1 | 35.5 | 9.7 | 26.5 | 16.7 | 89.8 |
| Code tương tự, top-3 | 37.2 | 7.3 | 43.5 | 12.6 | 96.6 |
| Viết nháp → tra KB → sửa | 21.7 | 7.1 | 34.0 | 0.0 | 2.0 |

## Giới hạn

- Chấm bằng phân tích tĩnh (tên API, tham số), chưa chạy code.
- Nhóm "Cần API cũ" chỉ gồm `applymap` và `Styler.render` (59 mẫu code).
- BWT = 0 của migration path là hệ quả của thiết kế: KB chỉ ghi thêm và tra theo phiên bản.
- Các bảng "truy hồi đúng thẻ KB" là mức trần. Mức thực tế xem bảng tự truy hồi.
- `DataFrame.items` và `Series.items` trước 0.21 đã được đính chính (`kb/corrections.json`).

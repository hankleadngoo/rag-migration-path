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
| M1. Đúng API + tham số ↑ | 30.0 | 82.2 | +52.2 [+47.0; +57.3] |
| M2. Gọi API lỗi thời ↓ | 16.2 | 4.8 | -11.4 [-15.1; -7.7] |
| M3. Gọi API chưa tồn tại ↓ | 1.1 | 0.0 | -1.1 [-2.4; -0.1] |
| M4. Không gọi API đích ↓ | 52.3 | 11.0 | -41.4 [-47.0; -35.9] |
| M5. Xác suất nghiêng về API đúng ↑ | 67.7 | 96.0 | +28.2 [+23.9; +32.9] |

M6. Trong 175 ca model vốn gọi sai, idea sửa được **72.0%**. M7. Trong 308 ca vốn đúng, idea làm hỏng **2.3%**.

### M1 theo nhóm (%)

| Nhóm | Số lượt | Không áp dụng | RAG phẳng (đối chứng) | RAG migration path |
|---|---|---|---|---|
| numpy | 180 | 38.9 | 88.3 | 83.3 |
| pandas | 833 | 28.1 | 71.7 | 82.0 |
| Cần API mới | 864 | 31.2 | 83.8 | 81.1 |
| Cần API cũ | 149 | 22.8 | 21.5 | 88.6 |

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
| `pandas.DataFrame.swapaxes` → `transpose` | 58 | 13.8 | 56.9 |
| `pandas.Series.iteritems` → `items` | 90 | 64.4 | 93.3 |
| `pandas.Series.pad` → `ffill` | 64 | 37.5 | 95.3 |
| `pandas.io.formats.style.Styler.render` → `to_html` | 116 | 21.6 | 83.6 |

### Continual learning qua 6 mốc 2016–2026 (tính trên M5)

| Cách làm | M8. ACC trung bình cuối (%) | M9. BWT, điểm % (âm = quên) |
|---|---|---|
| Không áp dụng (model đóng băng) | 66.9 | 0.0 |
| RAG phẳng | 78.5 | -9.9 |
| RAG migration path | 97.5 | +0.0 |

### Khi RAG phải tự truy hồi (%)

| Cách truy hồi | M1 ↑ | Gọi sai phiên bản (M2+M3) ↓ | M6 sửa ca sai ↑ | M7 hỏng ca đúng ↓ | M10 đổi dòng không liên quan ↓ |
|---|---|---|---|---|---|
| Không áp dụng | 30.0 | 17.3 | – | – | 0.0 |
| Nhúng tài liệu KB, top-1 | 48.7 | 9.5 | 46.9 | 20.8 | – |
| Code tương tự, top-1 | 51.8 | 8.3 | 36.0 | 13.3 | 78.0 |
| Code tương tự, top-3 | 61.6 | 7.2 | 40.6 | 8.8 | 95.3 |
| Viết nháp → tra KB → sửa | 41.6 | 4.0 | 69.7 | 0.0 | 1.0 |

## Qwen2.5-Coder-1.5B

### Không áp dụng và có áp dụng idea (truy hồi đúng thẻ KB)

| Metric (%) | Không áp dụng | Có áp dụng | Chênh lệch, điểm % [CI 95%] |
|---|---|---|---|
| M1. Đúng API + tham số ↑ | 19.2 | 56.7 | +37.4 [+32.1; +42.7] |
| M2. Gọi API lỗi thời ↓ | 14.6 | 4.8 | -9.8 [-13.2; -6.6] |
| M3. Gọi API chưa tồn tại ↓ | 0.6 | 0.0 | -0.6 [-1.1; -0.2] |
| M4. Không gọi API đích ↓ | 65.3 | 32.4 | -32.9 [-38.6; -26.8] |
| M5. Xác suất nghiêng về API đúng ↑ | 66.5 | 81.2 | +14.7 [+11.3; +18.4] |

M6. Trong 154 ca model vốn gọi sai, idea sửa được **57.8%**. M7. Trong 198 ca vốn đúng, idea làm hỏng **10.1%**.

### M1 theo nhóm (%)

| Nhóm | Số lượt | Không áp dụng | RAG phẳng (đối chứng) | RAG migration path |
|---|---|---|---|---|
| numpy | 180 | 14.4 | 37.8 | 36.7 |
| pandas | 833 | 20.3 | 47.7 | 61.0 |
| Cần API mới | 864 | 18.5 | 50.6 | 52.9 |
| Cần API cũ | 149 | 23.5 | 18.8 | 78.5 |

### M1 theo cặp API (%)

| Cặp API | Số lượt | Không áp dụng | Có áp dụng |
|---|---|---|---|
| `numpy.alltrue` → `all` | 60 | 0.0 | 21.7 |
| `numpy.cumproduct` → `cumprod` | 60 | 10.0 | 25.0 |
| `numpy.product` → `prod` | 60 | 33.3 | 63.3 |
| `pandas.DataFrame.applymap` → `map` | 180 | 15.6 | 60.0 |
| `pandas.DataFrame.first` → `loc` | 48 | 25.0 | 83.3 |
| `pandas.DataFrame.iteritems` → `items` | 90 | 21.1 | 31.1 |
| `pandas.DataFrame.last` → `loc` | 38 | 5.3 | 39.5 |
| `pandas.DataFrame.pad` → `ffill` | 84 | 19.0 | 66.7 |
| `pandas.DataFrame.select` → `loc` | 65 | 20.0 | 66.2 |
| `pandas.DataFrame.swapaxes` → `transpose` | 58 | 20.7 | 86.2 |
| `pandas.Series.iteritems` → `items` | 90 | 27.8 | 75.6 |
| `pandas.Series.pad` → `ffill` | 64 | 25.0 | 57.8 |
| `pandas.io.formats.style.Styler.render` → `to_html` | 116 | 22.4 | 54.3 |

### Continual learning qua 6 mốc 2016–2026 (tính trên M5)

| Cách làm | M8. ACC trung bình cuối (%) | M9. BWT, điểm % (âm = quên) |
|---|---|---|
| Không áp dụng (model đóng băng) | 73.6 | 0.0 |
| RAG phẳng | 78.0 | -6.3 |
| RAG migration path | 86.9 | +0.0 |

### Khi RAG phải tự truy hồi (%)

| Cách truy hồi | M1 ↑ | Gọi sai phiên bản (M2+M3) ↓ | M6 sửa ca sai ↑ | M7 hỏng ca đúng ↓ | M10 đổi dòng không liên quan ↓ |
|---|---|---|---|---|---|
| Không áp dụng | 19.2 | 15.2 | – | – | 0.0 |
| Nhúng tài liệu KB, top-1 | 35.1 | 7.2 | 37.7 | 17.2 | – |
| Code tương tự, top-1 | 39.1 | 8.9 | 31.2 | 18.2 | 88.8 |
| Code tương tự, top-3 | 37.6 | 6.4 | 43.5 | 25.3 | 91.9 |
| Viết nháp → tra KB → sửa | 26.4 | 4.7 | 52.6 | 1.5 | 1.4 |

## Giới hạn

- Chấm bằng phân tích tĩnh (tên API, tham số), chưa chạy code.
- Nhóm "Cần API cũ" chỉ gồm `applymap` và `Styler.render` (59 mẫu code).
- BWT = 0 của migration path là hệ quả của thiết kế: KB chỉ ghi thêm và tra theo phiên bản.
- Các bảng "truy hồi đúng thẻ KB" là mức trần. Mức thực tế xem bảng tự truy hồi.
- `DataFrame.items` và `Series.items` trước 0.21 đã được đính chính (`kb/corrections.json`).

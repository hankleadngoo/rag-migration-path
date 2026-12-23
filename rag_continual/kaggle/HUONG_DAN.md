# Chạy trên Kaggle

**Cần:** tài khoản Kaggle đã xác minh số điện thoại (để bật GPU và Internet).

**Tạo file zip trước** (repo GitHub không kèm zip), trong thư mục `rag_continual/`:

```
python -X utf8 kaggle/make_bundle.py                                  # -> kaggle/rag_kaggle.zip (numpy + pandas)
python -X utf8 kaggle/make_bundle.py --libs rest --out rag_m1m2.zip   # -> kaggle/rag_m1m2.zip (6 thư viện còn lại)
```

1. **Tải dữ liệu lên.** Mở <https://www.kaggle.com/datasets>, chọn **New Dataset**, kéo thả `rag_kaggle.zip`, đặt tên (vd. `rag-kaggle`), để **Private**, bấm **Create**. Chờ Kaggle xử lý xong.
2. **Tạo notebook.** Mở <https://www.kaggle.com/code>, chọn **New Notebook**, rồi **File → Import Notebook** và chọn `rag_kaggle.ipynb`.
3. **Cài đặt ở khung bên phải.**
   - **Add Input**: chọn dataset vừa tạo.
   - **Accelerator**: **GPU T4 x2** (không chọn P100).
   - **Internet**: **On**.
4. **Chạy thử.** Chạy lần lượt các cell tới hết mục 3. Cần thấy `331/331 ... đạt`, `lệch: 0` và `chạy thử đạt`.
5. **Chạy thật.** Bấm **Save Version → Save & Run All (Commit)**, nhớ chọn GPU trong phần cài đặt của phiên bản. Sau đó có thể tắt máy.
6. **Lấy kết quả.** Mở phiên bản vừa chạy, vào tab **Output**, tải `ket_qua_rag.zip`.

## Trong `ket_qua_rag.zip`

| File | Nội dung |
|---|---|
| `KET_QUA.md` | Bảng so sánh không áp dụng và có áp dụng |
| `so_sanh/metrics.csv` | Mọi metric M1–M10 theo model, nhóm và cặp API |
| `so_sanh/code_<model>.html` | Code hai bên cạnh nhau, có bộ lọc (mở bằng trình duyệt) |
| `so_sanh/code_<model>.csv` | Cùng nội dung, mở bằng Excel |
| `<model>/*.jsonl` | Bản ghi thô từng lượt |

## Khi có lỗi

- **`Không thấy dữ liệu`**: chưa Add Input dataset.
- **`Chưa bật GPU`**: chưa chọn Accelerator, hoặc đã hết hạn mức GPU trong tuần.
- **`no kernel image is available`**: đang dùng P100, đổi sang T4 x2.
- **Lỗi khi tải model hoặc `pip install`**: chưa bật Internet.
- **Cell mục 4 bị dừng giữa chừng**: chạy lại chính cell đó, các mẫu đã sinh được dùng lại (trong cùng phiên).

Nếu sửa code trên máy, chạy `python -X utf8 kaggle/make_bundle.py` rồi tải zip mới lên bằng **New Version** của dataset.

# Chạy M1, M2 trên 6 thư viện còn lại

Dùng cặp file `rag_m1m2.zip` và `rag_m1m2.ipynb`, các bước giống phần trên:

1. **New Dataset**, tải lên `rag_m1m2.zip` (khoảng 21 MB), để Private.
2. **New Notebook → File → Import Notebook**, chọn `rag_m1m2.ipynb`.
3. **Add Input** dataset vừa tạo, **GPU T4 x2**, **Internet On**.
4. Chạy tới hết mục 3. Cần thấy cả 6 thư viện `N/N`, dòng `đạt`, và dòng `Độ chính xác dùng cho từng model`.
5. **Save Version → Save & Run All**. Mặc định khoảng 19.000 lượt sinh code cho mỗi model, ước tính 1–3 giờ.
6. Tải `ket_qua_m1m2.zip` ở tab **Output**.

Muốn chạy nhanh để thử: đặt `PER_MAPPING = 3` ở cell đầu. Muốn chạy một phần: sửa `LIBS`, ví dụ `"scipy,seaborn"`.

Lần chạy trước, Qwen ở fp16 trên Kaggle cho kết quả lệch so với máy tham chiếu. Bước thử nhanh ở mục 3 giờ tự phát hiện điều này
và chuyển Qwen sang fp32 (chậm hơn khoảng 2 lần). Model nào đã chạy fp32 được ghi trong `do_chinh_xac.txt`.

| File trong `ket_qua_m1m2.zip` | Nội dung |
|---|---|
| `m1m2/KET_QUA_M1_M2.md` | M1, M2 chưa áp dụng và áp dụng, theo thư viện và theo nhóm |
| `m1m2/tong_hop.csv` | Một dòng cho mỗi model × thư viện |
| `m1m2/theo_cap_api.csv` | Một dòng cho mỗi model × cặp API |
| `m1m2/theo_chunk.csv` | Một dòng cho mỗi model × chunk (cặp API ở một mốc phiên bản) |
| `m1m2/code_<model>.csv` | Code trước và sau khi áp dụng, kèm ghi chú KB |

Sửa code trên máy thì đóng gói lại: `python -X utf8 kaggle/make_bundle.py --libs rest --out rag_m1m2.zip`.

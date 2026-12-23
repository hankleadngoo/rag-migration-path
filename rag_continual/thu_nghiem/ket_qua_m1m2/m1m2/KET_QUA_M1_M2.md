# M1 và M2 của RAG theo migration path

**Chưa áp dụng:** model chỉ được cho biết phiên bản thư viện. **Áp dụng:** thêm một dòng ghi chú lấy từ chunk migration path đúng với phiên bản đó, đặt sát dòng đang viết.

- **M1, đúng API + tham số (%):** gọi đúng API của phiên bản, tham số không trái chữ ký, không chép nguyên chữ ký từ ghi chú. Cao là tốt.
- **M2, gọi API lỗi thời:** số lượt (và %) gọi API đã deprecated hoặc bị gỡ ở phiên bản đó. Thấp là tốt.
- **Lượt:** một mẫu code ở một phiên bản, chỉ tính khi đúng một trong hai API là lựa chọn đúng.
- **Chunk:** một cặp API ở một mốc phiên bản. M1 trung bình theo chunk = trung bình M1 (áp dụng) của từng chunk được dùng.
- **CI 95%:** bootstrap 2.000 lần theo mẫu code. Ghi chú được đưa đúng (mức trần, chưa tính lỗi truy hồi).

## DeepSeek-Coder-1.3B

| Thư viện | Mẫu code | Lượt | M1 chưa áp dụng | M1 áp dụng | Chênh lệch M1 [CI 95%] | M2 chưa áp dụng: số (%) | M2 áp dụng: số (%) | Chunk được dùng | M1 trung bình theo chunk |
|---|---|---|---|---|---|---|---|---|---|
| pytorch | 547 | 2493 | 38.5 | **70.3** | +31.8 [+27.8; +35.9] | 272 (10.9) | 27 (1.1) | 66 | 71.6 |
| scikit-learn | 41 | 246 | 44.3 | **50.4** | +6.1 [-5.3; +17.1] | 25 (10.2) | 0 (0.0) | 22 | 37.3 |
| scipy | 380 | 1672 | 24.6 | **59.1** | +34.4 [+29.3; +39.7] | 177 (10.6) | 210 (12.6) | 54 | 54.0 |
| seaborn | 60 | 300 | 30.3 | **92.0** | +61.7 [+52.3; +71.0] | 4 (1.3) | 0 (0.0) | 10 | 92.0 |
| tensorflow | 679 | 3091 | 23.6 | **43.8** | +20.2 [+16.9; +23.3] | 435 (14.1) | 406 (13.1) | 129 | 40.5 |
| transformers | 42 | 168 | 4.8 | **90.5** | +85.7 [+75.0; +94.6] | 6 (3.6) | 3 (1.8) | 44 | 89.3 |
| **Tất cả** | 1749 | 7970 | 29.0 | **58.3** | +29.3 [+27.1; +31.5] | 919 (11.5) | 646 (8.1) | 325 | 57.0 |

| Nhóm | Mẫu code | Lượt | M1 chưa áp dụng | M1 áp dụng | Chênh lệch M1 [CI 95%] | M2 chưa áp dụng: số (%) | M2 áp dụng: số (%) | Chunk được dùng | M1 trung bình theo chunk |
|---|---|---|---|---|---|---|---|---|---|
| Cần API mới | 1727 | 6700 | 31.3 | **62.8** | +31.4 [+28.9; +33.9] | 919 (13.7) | 610 (9.1) | 274 | 59.0 |
| Cần API cũ | 722 | 1270 | 16.5 | **34.6** | +18.0 [+14.3; +22.0] | 0 (0.0) | 36 (2.8) | 51 | 46.5 |

## Qwen2.5-Coder-1.5B

| Thư viện | Mẫu code | Lượt | M1 chưa áp dụng | M1 áp dụng | Chênh lệch M1 [CI 95%] | M2 chưa áp dụng: số (%) | M2 áp dụng: số (%) | Chunk được dùng | M1 trung bình theo chunk |
|---|---|---|---|---|---|---|---|---|---|
| pytorch | 547 | 2493 | 8.9 | **14.9** | +6.0 [+3.7; +8.2] | 657 (26.4) | 545 (21.9) | 66 | 13.9 |
| scikit-learn | 41 | 246 | 6.5 | **3.3** | -3.3 [-10.2; +2.8] | 35 (14.2) | 35 (14.2) | 22 | 2.4 |
| scipy | 380 | 1672 | 5.4 | **18.5** | +13.1 [+9.4; +16.9] | 21 (1.3) | 45 (2.7) | 54 | 16.5 |
| seaborn | 60 | 300 | 0.0 | **0.0** | +0.0 [+0.0; +0.0] | 0 (0.0) | 0 (0.0) | 10 | 0.0 |
| tensorflow | 679 | 3091 | 5.8 | **11.8** | +6.0 [+3.6; +8.6] | 114 (3.7) | 41 (1.3) | 129 | 10.5 |
| transformers | 42 | 168 | 4.2 | **36.9** | +32.7 [+20.2; +45.8] | 12 (7.1) | 6 (3.6) | 44 | 22.5 |
| **Tất cả** | 1749 | 7970 | 6.5 | **14.0** | +7.5 [+6.1; +9.0] | 839 (10.5) | 672 (8.4) | 325 | 12.9 |

| Nhóm | Mẫu code | Lượt | M1 chưa áp dụng | M1 áp dụng | Chênh lệch M1 [CI 95%] | M2 chưa áp dụng: số (%) | M2 áp dụng: số (%) | Chunk được dùng | M1 trung bình theo chunk |
|---|---|---|---|---|---|---|---|---|---|
| Cần API mới | 1727 | 6700 | 6.2 | **14.1** | +7.9 [+6.3; +9.6] | 839 (12.5) | 672 (10.0) | 274 | 12.4 |
| Cần API cũ | 722 | 1270 | 8.0 | **13.6** | +5.7 [+2.9; +8.7] | 0 (0.0) | 0 (0.0) | 51 | 15.9 |

Chi tiết theo cặp API: `theo_cap_api.csv`. Theo chunk: `theo_chunk.csv`. Code trước và sau: `code_<model>.csv`.

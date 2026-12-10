# Kiểm tra toàn vẹn dữ liệu TV2

- Trạng thái dữ liệu theo `version.json`: **`pending_independent_review`** (chưa khóa: chờ TV1/TV2 rà nghĩa độc lập)
- Seed tạo lỗi: `17`; số câu khai báo: `{'dev': 180, 'test': 720}`
- Kết quả: **TẤT CẢ KHỚP**

Sinh bởi `python eval/src/tv2_integrity.py`. `review_tv1.csv` / `review_tv2.csv` không nằm trong bảng hash (để từng người điền riêng).

| File | Số dòng | SHA-256 thực tế | Khớp version.json |
| --- | ---: | --- | --- |
| `calibration_manifest.jsonl` | 1000 | `7f6a3e237b6f025bbf95235e8154dff6b35129a21e28a49fcfe55e1a5000f41b` | có |
| `candidates.jsonl` | 1000 | `8d8ae69b7609d2d8ce5aebfa670b2e6e2c1f838b16d0798ed979ae1d3fb84d65` | có |
| `dedup.jsonl` | 223 | `2dfc0a8565ff98c20a3d917d0339e2d097274a396be1903e54f203c1407137b6` | có |
| `dev.jsonl` | 180 | `1bfcbe1d0478565b764efd6dc61285e09a2f6feec097809f680038b3053047c5` | có |
| `dev_manifest.jsonl` | 180 | `99939ef95bd3a92f14cf403515c863e2b0543f230275692e997577b93c146c5b` | có |
| `exclude_documents.json` | - | `08bd39dcdc00b29db4aa53b6a4ae0862e57fd26fa347cd37c64dc7553db470f2` | có |
| `missing_pairs.json` | - | `5dd7798528e76f1eb56c6c901b6d6c6311c49f4e26f2ce41fa62eacf507b1d81` | có |
| `pilot20.jsonl` | 20 | `d66bcac59713a31858a6e4ca1ceb6405a8f0175fa0eeebbf9579d876bca7282b` | có |
| `test.jsonl` | 720 | `1811fac343057686d99680f91447a38ae17ddf537fb3637b56bdd8cfe4df92ae` | có |
| `test_manifest.jsonl` | 720 | `9f4d20bbc195bf02874388ae82cacbb633493222e0890ec8ddf55b7a43496025` | có |

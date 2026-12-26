# Kiểm tra toàn vẹn dữ liệu TV2

Bản **`frozen_candidate`** dùng seed 17. Nguồn có 180 câu dev và 720 câu test.

Mọi mã SHA-256 đều khớp với `version.json`.

Tạo lại bằng `python eval/src/tv2_integrity.py`. Xem [kết quả duyệt](../../docs/week1_review.md) để biết phạm vi chấm.

| File | Số dòng | SHA-256 thực tế | Khớp version.json |
| --- | ---: | --- | --- |
| `active_manifest.jsonl` | 897 | `51a72170ebee16957e30f7b88e4e418d44f0765d6f4efaa10a97c2303307c04c` | có |
| `adjudication.json` | - | `dcd0b12ae1be876d2734fe5a3dd29d796ddd55c805dce1211768cd4f3806d1b8` | có |
| `calibration_manifest.jsonl` | 1000 | `7f6a3e237b6f025bbf95235e8154dff6b35129a21e28a49fcfe55e1a5000f41b` | có |
| `candidates.jsonl` | 1000 | `8d8ae69b7609d2d8ce5aebfa670b2e6e2c1f838b16d0798ed979ae1d3fb84d65` | có |
| `dedup.jsonl` | 223 | `2dfc0a8565ff98c20a3d917d0339e2d097274a396be1903e54f203c1407137b6` | có |
| `dev.jsonl` | 180 | `1bfcbe1d0478565b764efd6dc61285e09a2f6feec097809f680038b3053047c5` | có |
| `dev_manifest.jsonl` | 180 | `99939ef95bd3a92f14cf403515c863e2b0543f230275692e997577b93c146c5b` | có |
| `exclude_documents.json` | - | `08bd39dcdc00b29db4aa53b6a4ae0862e57fd26fa347cd37c64dc7553db470f2` | có |
| `missing_pairs.json` | - | `5dd7798528e76f1eb56c6c901b6d6c6311c49f4e26f2ce41fa62eacf507b1d81` | có |
| `pilot20.jsonl` | 20 | `d66bcac59713a31858a6e4ca1ceb6405a8f0175fa0eeebbf9579d876bca7282b` | có |
| `review_tv1.csv` | - | `f3a30566c8510f84157158c6b8498e5deb901acf40cbe1b2340de3fe159167b5` | có |
| `review_tv2.csv` | - | `f35d5a38c1b425376fdb56337f7feae33f144d7d5a1a1728b2bb00b373ffa90e` | có |
| `test.jsonl` | 720 | `1811fac343057686d99680f91447a38ae17ddf537fb3637b56bdd8cfe4df92ae` | có |
| `test_manifest.jsonl` | 720 | `9f4d20bbc195bf02874388ae82cacbb633493222e0890ec8ddf55b7a43496025` | có |

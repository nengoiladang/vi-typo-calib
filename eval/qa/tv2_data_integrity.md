# Kiểm tra toàn vẹn dữ liệu TV2

Bản **`frozen`** dùng seed 17. Nguồn có 180 câu dev và 720 câu test.

Mọi mã SHA-256 đều khớp với `version.json`.

Tạo lại bằng `python eval/src/tv2_integrity.py`. Xem [kết quả duyệt](../../docs/week1_review.md) để biết phạm vi chấm.

| File | Số dòng | SHA-256 thực tế | Khớp version.json |
| --- | ---: | --- | --- |
| `active_manifest.jsonl` | 888 | `9d9654e4467b73c0a858a2a636ec174e1dcb7306c564fa4e9001e71aab620bde` | có |
| `adjudication.json` | - | `869f4279fb3536839ffeb242aa7fd1c90b16fd07de0e1ed76c21f7f215932ad2` | có |
| `calibration_manifest.jsonl` | 1000 | `7f6a3e237b6f025bbf95235e8154dff6b35129a21e28a49fcfe55e1a5000f41b` | có |
| `candidates.jsonl` | 1000 | `8d8ae69b7609d2d8ce5aebfa670b2e6e2c1f838b16d0798ed979ae1d3fb84d65` | có |
| `dedup.jsonl` | 223 | `2dfc0a8565ff98c20a3d917d0339e2d097274a396be1903e54f203c1407137b6` | có |
| `dev.jsonl` | 180 | `1bfcbe1d0478565b764efd6dc61285e09a2f6feec097809f680038b3053047c5` | có |
| `dev_manifest.jsonl` | 180 | `99939ef95bd3a92f14cf403515c863e2b0543f230275692e997577b93c146c5b` | có |
| `exclude_documents.json` | - | `08bd39dcdc00b29db4aa53b6a4ae0862e57fd26fa347cd37c64dc7553db470f2` | có |
| `missing_pairs.json` | - | `5dd7798528e76f1eb56c6c901b6d6c6311c49f4e26f2ce41fa62eacf507b1d81` | có |
| `pilot20.jsonl` | 20 | `d66bcac59713a31858a6e4ca1ceb6405a8f0175fa0eeebbf9579d876bca7282b` | có |
| `review_tv1.csv` | - | `42138f182ff0a4b1cc8620204b40dd666e91157b55025348a812e0967bb04cff` | có |
| `review_tv2.csv` | - | `b289d39c89b23b26661b48b11ce2f60189e5cf0ed71bb3c3c76d094181b293d5` | có |
| `test.jsonl` | 720 | `1811fac343057686d99680f91447a38ae17ddf537fb3637b56bdd8cfe4df92ae` | có |
| `test_manifest.jsonl` | 720 | `9f4d20bbc195bf02874388ae82cacbb633493222e0890ec8ddf55b7a43496025` | có |

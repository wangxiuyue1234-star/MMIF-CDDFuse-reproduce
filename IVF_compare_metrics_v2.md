# IVF Official vs Own Checkpoint Metrics

## 权重说明

| 类型 | 权重文件 | 测试脚本 | 结果目录 |
|---|---|---|---|
| 官方 CDDFuse_IVF | `models/CDDFuse_IVF.pth` | `test_IVF.py` | `test_result/` |
| 自训练 v1 CDDFuse_IVF_own | `models/CDDFuse_IVF_own.pth` | `test_IVF_own.py` | `test_result_IVF_own/` |
| 自训练 v2 CDDFuse_IVF_own_v2 | `models/CDDFuse_IVF_own_v2.pth` | `test_IVF_own_v2.py` | `test_result_IVF_own_v2/` |

---

## TNO

| 模型 | EN | SD | SF | MI | SCD | VIF | Qabf | SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 官方 CDDFuse_IVF | 7.12 | 46.00 | 13.15 | 2.19 | 1.76 | 0.77 | 0.54 | 1.03 |
| 自训练 v1 CDDFuse_IVF_own | 7.10 | 46.70 | 13.09 | 2.41 | 1.69 | 0.82 | 0.56 | 1.01 |
| 自训练 v2 CDDFuse_IVF_own_v2 | 7.17 | 45.49 | 13.96 | 2.42 | 1.65 | 0.81 | 0.56 | 0.96 |

## RoadScene

| 模型 | EN | SD | SF | MI | SCD | VIF | Qabf | SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 官方 CDDFuse_IVF | 7.43 | 54.66 | 16.36 | 2.30 | 1.81 | 0.69 | 0.52 | 0.98 |
| 自训练 v1 CDDFuse_IVF_own | 7.34 | 51.20 | 15.63 | 2.48 | 1.74 | 0.72 | 0.55 | 0.96 |
| 自训练 v2 CDDFuse_IVF_own_v2 | 7.39 | 50.98 | 15.97 | 2.48 | 1.71 | 0.71 | 0.56 | 0.92 |

## MSRS

| 模型 | EN | SD | SF | MI | SCD | VIF | Qabf | SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 官方 CDDFuse_IVF | 6.70 | 43.38 | 11.56 | 3.47 | 1.62 | 1.05 | 0.69 | 1.00 |
| 自训练 v1 CDDFuse_IVF_own | 6.69 | 43.01 | 11.62 | 3.79 | 1.64 | 1.07 | 0.71 | 1.00 |
| 自训练 v2 CDDFuse_IVF_own_v2 | 6.70 | 42.87 | 11.66 | 3.76 | 1.61 | 1.06 | 0.72 | 1.00 |

---

## 说明

- `官方 CDDFuse_IVF` 使用官方提供的 IVF 权重。
- `自训练 v1 CDDFuse_IVF_own` 是前一次自训练权重的测试结果。
- `自训练 v2 CDDFuse_IVF_own_v2` 是本次规范训练后生成的新权重测试结果。
- 这些指标用于评价融合图像质量；后续如果接检测任务，还需要继续比较 Precision、Recall、mAP50、mAP50-95 等检测指标。
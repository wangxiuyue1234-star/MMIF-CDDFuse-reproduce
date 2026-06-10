# IVF Official vs Own Checkpoint Metrics

## 权重说明

| 类型 | 权重文件 | 测试脚本 | 结果目录 |
|---|---|---|---|
| 官方 CDDFuse_IVF | `models/CDDFuse_IVF.pth` | `test_IVF.py` | `test_result/` |
| 自训练 CDDFuse_IVF_own | `models/CDDFuse_IVF_own.pth` | `test_IVF_own.py` | `test_result_IVF_own/` |

---

## TNO

| 模型 | EN | SD | SF | MI | SCD | VIF | Qabf | SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 官方 CDDFuse_IVF | 7.12 | 46.00 | 13.15 | 2.19 | 1.76 | 0.77 | 0.54 | 1.03 |
| 自训练 CDDFuse_IVF_own | 7.10 | 46.70 | 13.09 | 2.41 | 1.69 | 0.82 | 0.56 | 1.01 |

---

## RoadScene

| 模型 | EN | SD | SF | MI | SCD | VIF | Qabf | SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 官方 CDDFuse_IVF | 7.43 | 54.66 | 16.36 | 2.30 | 1.81 | 0.69 | 0.52 | 0.98 |
| 自训练 CDDFuse_IVF_own | 7.34 | 51.20 | 15.63 | 2.48 | 1.74 | 0.72 | 0.55 | 0.96 |

---

## MSRS

| 模型 | EN | SD | SF | MI | SCD | VIF | Qabf | SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 官方 CDDFuse_IVF | 6.70 | 43.38 | 11.56 | 3.47 | 1.62 | 1.05 | 0.69 | 1.00 |
| 自训练 CDDFuse_IVF_own | 6.69 | 43.01 | 11.62 | 3.79 | 1.64 | 1.07 | 0.71 | 1.00 |

---

## 简要观察

- 在 **TNO** 上，自训练权重的 MI、VIF、Qabf 略高，但 EN、SF、SCD 略低。
- 在 **RoadScene** 上，官方权重在 EN、SD、SF、SCD 上更高，自训练权重在 MI、VIF、Qabf 上更高。
- 在 **MSRS** 上，自训练权重的 MI、SCD、VIF、Qabf 略高，说明它在 MSRS 测试集上并没有明显崩掉。
- 这些只是融合图像质量指标，后续是否有利于检测，还需要用 mAP、Precision、Recall 等检测指标验证。

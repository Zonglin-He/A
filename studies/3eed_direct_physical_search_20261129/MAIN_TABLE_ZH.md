# 3EED 单目标指代主表

采用官方 single-object 评价协议。各格依次为 Acc@25 / Acc@50 / mIoU（%）。合并按查询等权，平台等权列对三个平台分别取平均。使用相同的 9,694 条已曝光公开 Val 查询，包括 Vehicle 3,782 条、Drone 2,984 条和 Quadruped 2,928 条。公开包缺 4 段 Vehicle Val。两个方法均使用冻结 Qwen，本方法无需训练。

| 方法 | Vehicle | Drone | Quadruped | 合并 | 平台等权 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen Qwen | 4.18 / 0.53 / 3.03 | 1.81 / 0.03 / 2.97 | 8.95 / 0.92 / 4.93 | 4.89 / 0.50 / 3.59 | 4.98 / 0.49 / 3.64 |
| **Direct Physical Box Search** | 82.87 / 32.34 / 42.07 | 48.26 / 10.69 / 22.37 | 45.94 / 15.10 / 24.55 | 61.06 / 20.47 / 30.72 | 59.02 / 19.37 / 29.67 |

## Shared Extent 历史对照

封存的 Union 核验器在相同查询上达到 65.13 / 33.73 / 36.04。Direct 的合并 mIoU 少 5.32 个百分点，Acc@50 少 13.27 个百分点。Direct 的候选 Oracle 为 47.48%，Shared Extent 为 40.74%，两者的候选数分别约为每条 1,672 和 10。Oracle 使用真值离线计算。

[论文方法](PAPER_METHOD_RESULTS.md) · [完整逐平台与有向 IoU 结果](REPORT_ZH.md) · [Shared Extent 四源历史结果](../3eed_shared_extent_table2_20261129/REPORT_ZH.md)

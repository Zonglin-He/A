# 外部资产核查

核查时间为 2026-11-29。正式预测选型、四源配置和权重均已固定。下列检查仅确认可用性。

| 数据或论文 | 已核查 | 剩余依赖 |
| --- | --- | --- |
| 3EED 原作者发布 | ZIP 可用，Union 下归档的一帧一条预测可复算。严格匹配 8,616 条，逐例 IoU 最大复算差小于 0.00004。 | 额外 1,078 条 Vehicle 文本没有可配对的发布预测。其它训练设置、BUTD-DETR、EDA 与 WildRefer 采用原论文 Table 2 的引用数值。 |
| SGV-I / SGV-T | BMVC 公开页面可确认两种设置及相对增益。作者主页链接的 OpenReview PDF 返回 403，公开摘要没有报告完整的绝对值矩阵和分母。 | 可核验的论文表格、代码/权重或逐例框。SGV-T 使用目标域自训练，单列。 |
| STRefer / LifeRefer | 作者公开 Drive 的 3.64 GB / 6.65 GB ZIP 支持 HTTP Range 并完成中央目录核验，分别有 20,898 / 12,798 个条目。JSON 只有时序索引或点云–图像关联索引。 | `strefer_test.json`、`liferefer_test.json` 及其逐例指代、标定和标注。README 所指的 Hugging Face 注释仓库返回 401。仓库本体没有这些 JSON。 |
| Mono3DRefer + KITTI | 已用冻结 Union 在 171 条、20 段录制的配对面板评分。3D 标注已按 KITTI Object 官方发布复核。 | 需另行定义并核验录制级无曝光的名单。此面板属于历史项目用过的样本。 |
| Talk2Car | 作者明确区分轻量版与带 LiDAR 的完整 nuScenes 配置。本地的 mini 样本已有使用记录。 | 完整发布的配对 RGB、LiDAR、标定与实例匹配，以及无曝光的查询清单。 |
| Talk2LiDAR | 作者 README 确认官方项目。检查到的 README 没有提供独立可评分的下载链接。 | 可验证的语言标注和对应 nuScenes 传感器。 |

[3EED 论文 Table 2](https://project-3eed.github.io/static/images/paper.pdf) · [3EED 作者权重和预测](https://huggingface.co/datasets/RRRong/3EED/blob/main/baseline_ckpt_pred.zip) · [SGV 公开页面](https://www.bmva.org/bmvc/2026/proceedings/papers/paper_01138.html) · [WildRefer 官方说明](https://github.com/4DVLab/WildRefer) · [Talk2Car 官方说明](https://github.com/talk2car/Talk2Car) · [Talk2LiDAR 官方说明](https://github.com/liuyuhang2021/Talk2LiDAR)

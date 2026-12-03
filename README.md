# 搜索行为模拟与离线评估｜AI 产品项目案例

将搜索用户的行为拆分为“如何改写查询、点击哪些结果、何时停止”，结合大模型与行为规则进行模拟，并用真实日志中的行为进行离线对照评价。

这是一个以论文研究为基础的精选代码与结果展示版本，不提供完整实验复现材料。已完成行为建模、实验对比和已有预测的指标核对；产品应用方案用于展示从研究问题走向工具设计的思考，尚未上线，也没有用户调研、商业收益或线上 A/B 实验的结论。

## 个人贡献

我提出研究选题，负责方法设计、实验设计与方法改进，以及论文写作与润色。工作覆盖从研究问题提出、方案设计到方法迭代和成果表达的过程。具体说明见[贡献与完成范围](portfolio/CONTRIBUTION_AND_STATUS.md)。

## 从这里开始

| 想了解什么 | 阅读入口 |
|---|---|
| 3 分钟理解问题、方案和价值 | [产品案例](portfolio/PRODUCT_CASE.md) |
| 为什么这样拆解问题和选择方案 | [设计决策与证据](portfolio/DECISIONS_AND_EVIDENCE.md) |
| 如果做成工具，用户怎么使用 | [产品需求草案](portfolio/PRODUCT_REQUIREMENTS.md) |
| 看一个具体例子 | [示例讲解](portfolio/DEMO_WALKTHROUGH.md) |
| 研究、第三方和本次整理各做了什么 | [贡献与完成范围](portfolio/CONTRIBUTION_AND_STATUS.md) |
| 完整目录与发布前检查 | [交付目录](DIRECTORY_GUIDE.md)、[检查清单](REVIEW_BEFORE_UPLOAD.md) |

## 已有结果支持什么

| 离线指标 | TianGong | THUIR2016 |
|---|---:|---:|
| 本方法查询 BLEU-2 | 0.2219 | 0.4560 |
| USimAgent 查询 BLEU-2 | 0.1134 | 0.1800 |
| 本方法点击 F1 | 0.3296 | 0.4615 |
| USimAgent 点击 F1 | 0.2139 | 0.3873 |

这些数值来自已有预测的离线评价，说明本项目设置下的行为拟合表现，不等同于搜索质量、用户满意度或业务收益提升，也未据此宣称统计显著性。查询和点击的评价单位不同，不能横向比较数值大小。数据来源、口径和限制见[证据说明](portfolio/DECISIONS_AND_EVIDENCE.md)。

## 方法流程

```mermaid
flowchart LR
    A[日志中的任务、可观测历史和已存搜索结果] --> B[查询重构 RQSim]
    A --> C[点击意愿与位置规则 WPCSim]
    A --> D[双路径停止 DPSim]
    B --> E[与日志行为分别对照评价]
    C --> E
    D --> E
    E --> F[基线对比、消融与问题分析]
```

三个模块按日志条件分别评价。生成查询不会触发新检索，预测点击不写入下一轮历史，预测停止不截断日志。当前实现不是连续自主搜索产品。

## 快速体验

Python 3.10+，在本仓库根目录执行：

```bash
python examples/offline_demo.py
```

只依赖 Python 标准库，无需数据、密钥或网络。示例展示合成评分的点击选择与停止规则，不生成论文预测。预期点击位置为 `[1, 2, 5]`，停止判定为 `true`。

需要查看研究入口时，安装基础依赖：

```bash
python -m pip install -r requirements.txt
python simulator.py --help
```

公开版仅提供部分提示词与代表性聚合指标，不包含完整研究数据、逐条预测、完整实验配置和复现记录。研究运行入口保留用于阅读实现，不承诺在此公开目录直接跑通全部实验；中文停止等分支所需的提示词未公开。可运行体验以离线示例为准。`.env.example` 为空白环境变量模板。

## 代码结构

`simulation/` 核心方法 · `prompt/` 提示词 · `baseline/` 对比方法 · `data/` 数据处理 · `evaluation/` 评价 · `examples/` 离线示例 · `portfolio/` 产品案例 · `results/` 聚合证据。详见[目录说明](DIRECTORY_GUIDE.md)。

本次精简未改写方法代码或剩余提示词。完整结果与审计资料仅在本地存档；本仓库展示的数值见 `results/selected_metrics.json`，公开范围见 [材料说明](docs/PUBLIC_SCOPE.md)。

参考基线：[USimAgent](https://github.com/Meow-E/USimAgent)。第三方实现不属于本项目原创，来源及尚待核对的许可信息见[第三方说明](docs/THIRD_PARTY.md)。论文部分表名与实际模型标识的差异保留在本地审计材料中，不以论文表名改写实际运行记录。

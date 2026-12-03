# 项目说明

本仓库精选展示研究框架、核心实现、部分提示词和代表性实验结果。完整研究数据、逐条预测和部分实验材料保留在本地。

## 运行入口

`python examples/offline_demo.py` 可直接运行合成示例，无需网络或密钥。

`simulator.py` 与各实验脚本用于阅读研究流程；运行完整研究实验需要另行准备相应数据和提示词。环境变量名称见 `.env.example`。

## 材料与来源

停止提示词展示版本为 `prompt/stop/dual_path_stop_v1.txt`。代表性结果见 `results/selected_metrics.json`。

第三方代码和提示词保留来源，见 `THIRD_PARTY.md`。本次仓库结构与文档整理使用了 AI 辅助，研究方法及结果保持原有来源。

# 总目录

```text
search_behavior_ai_product_portfolio/
├── README.md                      # 产品项目首页
├── portfolio/                     # 场景、决策、需求草案与示例讲解
├── simulation/                    # 查询、点击、停止方法代码
├── prompt/                        # 精选提示词；stop 只保留一份
├── baseline/                      # 基线实现与参考
├── data/                          # 数据处理代码，不含研究数据
├── evaluation/                    # 评价实现供阅读
├── examples/offline_demo.py        # 可直接运行的合成示例
├── experiments/                   # 研究辅助代码；所需材料并非全部公开
├── utils/                         # 共享工具与 API 封装
├── third_party/                   # 第三方来源代码
├── results/
│   ├── selected_metrics.json       # 代表性结果摘要
│   └── demo_validation.json        # 本次示例检查
├── docs/
│   ├── PUBLIC_SCOPE.md             # 公开范围及运行说明
│   └── THIRD_PARTY.md              # 第三方来源
├── simulator.py                   # 研究入口供阅读；非完整复现承诺
├── project_paths.py               # 路径工具
├── src/                           # 保留的兼容包
├── requirements*.txt              # 依赖说明
├── .env.example                   # 空白环境变量模板
├── .gitignore
└── REVIEW_BEFORE_UPLOAD.md
```

建议阅读 README、产品案例、设计决策和产品需求草案，再运行示例。完整审计、恢复工具与全部实验输出不随此公开目录发布。

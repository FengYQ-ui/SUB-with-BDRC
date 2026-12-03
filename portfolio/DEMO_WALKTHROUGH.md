# 示例讲解

在仓库根目录运行：

```bash
python examples/offline_demo.py
```

## 点击决策

示例输入为合成点击意愿分数 `[2.2, 1.8, 0.4, 1.8, 3.0]`。使用 gamma=1.25、tau=0.4671320486001369，计算 `score - gamma * ln(rank)`，大于阈值则选择。输出为第 1、2、5 个位置。

第 2 与第 4 个结果的意愿分数同为 1.8，但位置不同，最终选择不同。这个例子展示了语义意愿与位置规则如何共同影响点击决策。

## 停止决策

示例标签为 `information=uncertain`、`low_return=likely`，OR 规则输出 `stop=true`，表示低回报路径可以触发停止。

示例采用合成输入展示确定性后处理，无需模型调用、研究数据或第三方依赖。研究结果见[结果摘要](../results/selected_metrics.json)。

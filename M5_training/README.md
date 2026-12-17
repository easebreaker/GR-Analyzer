# M5 离线回归
在项目根目录运行 `python -m M5_training.run --demo --out outputs/demo/M5`。可改用 `--input features.json --split split.json`，分别为 FeatureRecord 数组和 train、calibration、test 三组互斥的 L 列表。

以 L 分组，按环境、粒度、类别及签名训练个体和共享模型。训练集内最多三折比较线性、二次、随机森林 MAE。独立校准集按实际/估计比值 P90 和正向低估量 P95 生成类别系数和绝对容差，少于两个校准长度时留空。store.json 仅存数值参数与清单，curves.csv 含逐样本预测，result.json 和 report.json 含模型及摘要。合成线性 MatMulV3 回归测试门槛为 1e-6 us。小样本分位数仅用于演示，分析模型仅保留协议。当前切分维度为 L。

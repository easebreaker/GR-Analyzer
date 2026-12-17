# M6 预测
在根目录运行
```
python -m M6_prediction.run --demo --out outputs/demo/M6
python -m M6_prediction.fallback.run --demo --out outputs/demo/fallback
python -m M6_prediction.tolerance.run --demo --out outputs/demo/tolerance
```
独立 demo 从合成样本构建模型和规则。实际使用以 `--input config.json` 替换 --demo，内含 graph、rules、context 对象和 knowledge 目录路径。可设 --mode kernel、direct 或 auto。自动模式先按兜底等级，再比较训练内 CV 误差。缺规则走直接预测，缺个体走类别、同环境同粒度可计算参考最大值或经验默认值。result.json 包含节点、阶段、实际计入的 Kernel 及总时间，report.json 含覆盖和风险。合成案例 29 us，10% 示例容差后为 31.9 us。fallback 比较去除规则和模型，tolerance 比较局部容差传播。仅支持串行或阶段屏障，跨流重叠须在 context 标明 multi_stream。预测前由 M1 校验图。未校准估值不用于部署认证。

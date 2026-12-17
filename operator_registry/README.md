# Operator Registry 算子注册表

M2–M6 共用离线快照和项目规则。安装[项目依赖](../README.md)后在仓库根目录运行，无需 NPU 或联网。

```bash
python -m operator_registry.run --demo --out outputs/demo/registry
python -m pytest -q operator_registry/tests
```

[11 个名称的示例报告](examples/report.md)使用[输入清单](examples/profile.json)，另从项目合成训练集选择模型。名称和已审核类别各覆盖 10/11，提取器覆盖 8/11，未知 1/11。未提供时延，加权列为 N/A。[带时延示例](examples/weighted.md)来自 M2 的 6 条合成事件，共 26 μs。执行 `sh verify.sh` 可复现两份报告。

## 分析自己的数据

```bash
python -m operator_registry.run --input outputs/demo/M2/result.json \
  --knowledge outputs/integration/train/knowledge --out outputs/registry
```

可省略 `--knowledge`，此时只报告建模策略和回退路径，现有模型显示为无。也可输入 JSON 名称列表或带 `context` 和 `events` 的对象。每条事件接受 `name`、`name_kind`、可选的非负有限 `duration_us`。真实 M2 的 `kernel_events` 使用 `kernel_type`。保留每次调用，重复名称会重复计数。

- `result.json` 和 `operators.csv` 保存标准名、匹配方式、别名、来源、平台、知识卡、候选、提取器、模型与回退顺序。`report.md` 供抽查，`report.json` 记录运行信息。
- `candidates.json` 单独列出未审核项。名称覆盖要求解析出唯一标准名，未知比例按未解析名称统计。类别覆盖要求命中项目审核规则，提取器覆盖要求已有绑定。每项分别计算命中实例数 / 总实例数和命中时延之和 / 已知时延之和。缺时延只参与计数，已知总时延为零时加权列为 N/A。时延求和不扣除并发重叠。
- 建模策略由项目定义。报告中的模型类型来自给定知识库，表示可查到的模型。实际预测还需通过 M6 的特征和适用范围检查。

## 身份与分类

```python
from operator_registry import lookup

assert lookup("mat_mul_v3", "cann_op")["standard_name"] == "MatMulV3"
assert lookup("MatMulV3", "kernel")["classification_status"] != "reviewed"
```

`profile` 用于未标注的算子名称，按前缀、集合通信名称和默认 CANN Op Type 分流。真实 Kernel 列应使用 `kernel`。`aclnn`、`hccl_api`、`collective`、`cann_op`、`onnx`、`directory` 和 `kernel` 分开查询。只在同一命名空间内尝试显式别名和唯一的大小写匹配。知识卡提及的 API 只作参考。平台字段保留注册代码和知识卡中的原始证据，空值表示未收集到约束，不能据此认定 910C 支持。

[规则文件](rules.yaml)按命名空间、官方目录或功能术语、具体名称指定性能类别。`reviewed` 表示项目已配置分类，硬件实测结果另行验证。例如同属 math 的 Mul 和 ReduceSum 分属两个类别。仅凭目录或名称片段得到的建议留在候选清单。

|性能类别|M4 提取器|示例|
|---|---|---|
|Matrix|matrix|MatMulV3|
|Elementwise|elementwise|Mul、Swish|
|Movement|data_movement|ConcatD、Transpose|
|Indexing|indexing|GatherV2|
|Communication|communication|AllReduce|
|Reduction|预留|ReduceSum|
|Composite|预留|FlashAttentionScore|

M4 的 Elementwise 工作量按元素数近似，不能作为 Swish 的精确指令数。M5 跳过未绑定的签名并记录 `skipped_signatures`。M6 先查同身份的单算子模型，再尝试兼容类别模型，之后按 `op_upperlimit` 和 `default_us` 回退。未知和预留类别跳过类别模型。

## 在内网增加适配

1. M2 真实事件默认按 Kernel 读取。如果导出列确实是 CANN Op Type，可设 `format.name_kind: cann_op` 或逐事件标明来源。保留原始名称、设备与软件版本。
2. 复制整份 rules.yaml 到内网私有目录，设置 `GR_OPERATOR_RULES` 指向副本。根据注册证据补充 `reviewed` 与同命名空间 `aliases`。可用 `GR_OPERATOR_CATALOG` 指定重建后的快照。每次修改后启动新进程。
3. 真实 Kernel 的 `kernel_bindings` 每项需要 `name`、`category`、`device_id`、`software_version`、`evidence`。填写真实追踪或注册证据，可单独绑定性能类。确认一对一关系后才填 `onnx_op`，需与 `local.onnx` 类别一致。同设备和软件版本一个 ONNX 算子只能配置一个目标。M3 还要检查事件关联、形状、类型和依赖。合成映射及尾部 Cast 仅供 demo。
4. 用已关联样本和屏蔽关联的对照样本验证，加入同名误配、版本变化等反例。注册表版本由快照及规则共同决定。变更后从 M2 重新解析、生成 M3 规则并重新训练 M5，避免复用旧版本知识。内部证据和 Profiling 留在内网。

## 来源与重建

[来源清单](sources.json)记录仓库、提交、文件路径和逐文件 SHA-256。[离线快照](catalog.json)只保存提取的元数据。以下为记录数，可能包含同一算子的多个入口。

- [ops-math](https://github.com/hicann/ops-math)、[ops-nn](https://github.com/hicann/ops-nn)、[ops-transformer](https://github.com/hicann/ops-transformer)、[ops-cv](https://github.com/hicann/ops-cv) 的 op_list 和 op_api_list 提供 1,339 条目录记录、1,213 条 ACLNN 记录。抽取选定定义的 OP_ADD 和平台配置。
- [HCCL](https://github.com/hicann/hccl) 头文件、图注册和接口文档提供 14 条 API、2 条集合通信记录。连同前述 OP_ADD，共解析 27 条 Op Type 注册。
- [CANNBot](https://gitcode.com/cann/cannbot-knowledge) 选取 Swish、GatherV2、FlashAttentionScore 三张卡，读取元数据和 API 引用。下载使用同提交的 GitHub 镜像。

```bash
python -m operator_registry.build --root outputs/catalog --fetch --out outputs/rebuilt.json
cmp operator_registry/catalog.json outputs/rebuilt.json
```

`--fetch` 只下载清单中本地缺失的文件。内网可提前按 `<root>/<repo>/<path>` 放好文件并去掉该选项。摘要不符或格式无法解析会报错。升级时先核验新提交与摘要，更新清单，检查重建差异和回归结果后再替换快照。

若已安装 CANN，设置真实 OPP 路径与版本后可独立扫描。当前支持顶层以算子名为键的 `*ops-info*.json`。结果仅作为候选留存。

```bash
python -m operator_registry.build --opp "$ASCEND_OPP_PATH" \
  --opp-version "$OPP_VERSION" --out outputs/opp-candidates.json
```

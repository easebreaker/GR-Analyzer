# M3 · 从 ONNX 节点匹配 Kernel 实例

输入为 M1 GraphInfo 和 M2 归一化 ProfileRun。训练时使用 `build_rules` 得到归属记录和规则，预测时使用 `apply_rules` 按签名和环境展开任务，无需待预测图的 Profiling。

## 三组对照

```bash
python -m M3_mapping.run --demo --out outputs/demo/M3
python -m M3_mapping.run --demo --mask-links --out outputs/demo/M3-blind
python -m M3_mapping.run --demo --mask-links --linked-only --out outputs/demo/M3-strict
```

实际输入用 `--input graph.json --profile profile.json` 代替 `--demo`。屏蔽只作用于内存中的副本。盲测先保留严格模式的节点归属用于事后比较，推断过程只读屏蔽后的事件。合成图中 5 个节点、6 个任务，屏蔽后自动路径应恢复全部归属，严格路径应为空。

## 匹配过程

1. 通过节点名、来源元数据与事件 correlation_id 建立索引。已指向某节点的事件不允许其他节点占用。关联冲突时保留异常。无法指向节点的原始 ID 仅作为事件分组线索。
2. 单 Rank、单流、已知具体形状和一致 dtype 时按算子语义和全部输入输出形状索引候选。真实 Kernel 使用[注册表](../operator_registry/README.md)中设备和软件版本匹配且含 onnx_op 的一对一绑定。仅合成示例内置默认域 MatMul→MatMulV3、Add、Sigmoid、Mul。合成示例可选的尾部 Cast 需与前一任务同流相邻，输入输出形状均为高层输出形状，时间顺序可靠，且图中没有显式 Cast。归属仍需人工抽查。
3. 时间戳可排序时，用直接依赖的前序和后继限制候选。互不依赖的分支不按图中位置强配。缺时间戳时只尝试唯一的单任务推断。不同流、重叠、相同起始时间或上下文显式声明 overlap / multi_stream 时停用自动推断。不会用测得时延猜归属。
4. 仅当节点只剩一组候选且组内所有事件都没有竞争者，才接受推断。保守筛选可能漏掉有效对应，尤其是融合、重复层和不完整采集。未覆盖的节点沿用 M6 回退流程。

| records.match_status | 含义 | 规则处理 |
|---|---|---|
| matched | 来源关联通过校验 | confirmed |
| inferred | 缺失或部分关联，唯一候选 | inferred，仅相同模型、图、节点、签名与执行环境使用 |
| ambiguous | 候选不唯一或事件有竞争 | 不生成规则 |
| unresolved | 证据缺失或冲突 | 不生成规则 |

## 输出解释

- result.json 包含 records、rules、specs、coverage 和 unresolved_nodes。记录中查看 evidence、reason、candidate_event_ids。推断 confidence 为 null，没有校准的正确概率。训练时逐样本记录位于训练输出目录的 mapping/ 下。
- report.json 的 node_coverage、time_coverage 包含推断，confirmed_time_coverage 只计来源已确认的事件。盲测用 blind_exact / blind_compared 衡量与既有关联一致的比例，用 blind_exact / blind_reference_nodes 衡量恢复率，分母为零时无结论。
- 已确认规则优先。可通过配置 context.mapping_policy 设为 linked_only 禁用推断。M6 实际使用推断任务时输出 inferred_nodes 和 validation_required，不以此路径认证时延边界。direct 路径不依赖本模块。

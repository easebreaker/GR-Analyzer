# Operator Registry · 合成样例

实例 11，带时延 0。未提供时延时不估算加权结果。

|指标|按实例|按已知时延|
|---|---:|---:|
|名称覆盖|90.91%|N/A|
|已审核类别覆盖|90.91%|N/A|
|提取器覆盖|72.73%|N/A|
|未识别比例|9.09%|N/A|

|原名|标准名 / 匹配|命名空间|功能分类 / 来源|性能类别 / 状态|提取器|现有模型类型 / 层级|回退顺序|
|---|---|---|---|---|---|---|---|
|MatMulV3|MatMulV3 / exact|cann_op|matmul [1](https://github.com/hicann/ops-nn/blob/2db344479e40b53ec907ee7c39debc8534f79971/matmul/mat_mul_v3/op_host/mat_mul_v3_def.cpp)|Matrix / reviewed|matrix|linear / individual|category → op_upperlimit → default_us|
|BatchMatMulV2|BatchMatMulV2 / exact|cann_op|matmul [2](https://github.com/hicann/ops-nn/blob/2db344479e40b53ec907ee7c39debc8534f79971/matmul/batch_mat_mul_v2/op_host/batch_mat_mul_v2_def.cpp)|Matrix / reviewed|matrix|linear / category|category → op_upperlimit → default_us|
|Mul|Mul / exact|cann_op|math [3](https://github.com/hicann/ops-math/blob/f641ed27235e48d61ccdb7644475a7e3f9953577/math/mul/op_host/mul_def.cpp)|Elementwise / reviewed|elementwise|linear / individual|category → op_upperlimit → default_us|
|Swish|Swish / exact|cann_op|activation [4](https://github.com/hicann/ops-nn/blob/2db344479e40b53ec907ee7c39debc8534f79971/activation/swish/op_host/swish_def.cpp) [5](https://gitcode.com/cann/cannbot-knowledge/blob/e86ed7ca9a036149ec99223c5fce79bd2e9aeb17/knowledge/ops/ascendc/operators/aclnn/nn/activation/swish.md)|Elementwise / reviewed|elementwise|polynomial / category|category → op_upperlimit → default_us|
|ConcatD|ConcatD / exact|cann_op|conversion [6](https://github.com/hicann/ops-math/blob/f641ed27235e48d61ccdb7644475a7e3f9953577/conversion/concat_d/op_host/concat_d_def.cpp)|Movement / reviewed|data_movement|linear / category|category → op_upperlimit → default_us|
|Transpose|Transpose / exact|cann_op|conversion [7](https://github.com/hicann/ops-math/blob/f641ed27235e48d61ccdb7644475a7e3f9953577/conversion/transpose/op_host/transpose_def.cpp)|Movement / reviewed|data_movement|linear / category|category → op_upperlimit → default_us|
|GatherV2|GatherV2 / exact|cann_op|index [8](https://github.com/hicann/ops-nn/blob/2db344479e40b53ec907ee7c39debc8534f79971/index/gather_v2/op_host/gather_v2_def.cpp) [9](https://gitcode.com/cann/cannbot-knowledge/blob/e86ed7ca9a036149ec99223c5fce79bd2e9aeb17/knowledge/ops/ascendc/operators/aclnn/nn/index/gather_v2_950.md)|Indexing / reviewed|indexing|无|category → op_upperlimit → default_us|
|AllReduce|AllReduce / exact|collective|集合通信 [10](https://github.com/hicann/hccl/blob/9653cc0fb596c7c0e08c57d1c52456d733786b43/docs/zh/api_ref/comm_op_interface/HcclAllReduce.md)|Communication / reviewed|communication|无|category → op_upperlimit → default_us|
|ReduceSum|ReduceSum / exact|cann_op|math [11](https://github.com/hicann/ops-math/blob/f641ed27235e48d61ccdb7644475a7e3f9953577/math/reduce_sum/op_host/reduce_sum_def.cpp)|Reduction / reviewed|—|无|op_upperlimit → default_us|
|FlashAttentionScore|FlashAttentionScore / exact|cann_op|attention [12](https://github.com/hicann/ops-transformer/blob/91de0d9959ab57be7fcbef8b0592d16c242c5955/attention/flash_attention_score/op_host/flash_attention_score_def.cpp) [13](https://gitcode.com/cann/cannbot-knowledge/blob/e86ed7ca9a036149ec99223c5fce79bd2e9aeb17/knowledge/ops/ascendc/operators/aclnn/transformer/attention/flash_attention_score_950.md)|Composite / reviewed|—|无|op_upperlimit → default_us|
|UnknownOp|— / unknown|cann_op|— |Unknown / unknown|—|无|op_upperlimit → default_us|

模型列展示匹配环境中的模型清单。实际使用还需特征兼容，未执行时延预测。reviewed 表示项目审核的分类，未验证 910C 性能。

注册表版本 `7680ad65dc6c2e5f1c72a54640f0aaea97f1bcbd4ddf70136d117f2ca01d0c56`
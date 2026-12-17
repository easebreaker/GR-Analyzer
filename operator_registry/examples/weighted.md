# Operator Registry · 合成样例

实例 6，带时延 6。未提供时延时不估算加权结果。

|指标|按实例|按已知时延|
|---|---:|---:|
|名称覆盖|100.00%|100.00%|
|已审核类别覆盖|100.00%|100.00%|
|提取器覆盖|100.00%|100.00%|
|未识别比例|0.00%|0.00%|

|原名|标准名 / 匹配|命名空间|功能分类 / 来源|性能类别 / 状态|提取器|现有模型类型 / 层级|回退顺序|
|---|---|---|---|---|---|---|---|
|MatMulV3|MatMulV3 / exact|cann_op|matmul [1](https://github.com/hicann/ops-nn/blob/2db344479e40b53ec907ee7c39debc8534f79971/matmul/mat_mul_v3/op_host/mat_mul_v3_def.cpp)|Matrix / reviewed|matrix|linear / individual|category → op_upperlimit → default_us|
|Add|Add / exact|cann_op|math [2](https://github.com/hicann/ops-math/blob/f641ed27235e48d61ccdb7644475a7e3f9953577/math/add/op_host/add_def.cpp)|Elementwise / reviewed|elementwise|linear / individual|category → op_upperlimit → default_us|
|Sigmoid|Sigmoid / exact|cann_op|activation [3](https://github.com/hicann/ops-nn/blob/2db344479e40b53ec907ee7c39debc8534f79971/activation/sigmoid/op_host/sigmoid_def.cpp)|Elementwise / reviewed|elementwise|linear / individual|category → op_upperlimit → default_us|
|Mul|Mul / exact|cann_op|math [4](https://github.com/hicann/ops-math/blob/f641ed27235e48d61ccdb7644475a7e3f9953577/math/mul/op_host/mul_def.cpp)|Elementwise / reviewed|elementwise|linear / individual|category → op_upperlimit → default_us|
|MatMulV3|MatMulV3 / exact|cann_op|matmul [1](https://github.com/hicann/ops-nn/blob/2db344479e40b53ec907ee7c39debc8534f79971/matmul/mat_mul_v3/op_host/mat_mul_v3_def.cpp)|Matrix / reviewed|matrix|linear / individual|category → op_upperlimit → default_us|
|Cast|Cast / exact|cann_op|math [5](https://github.com/hicann/ops-math/blob/f641ed27235e48d61ccdb7644475a7e3f9953577/math/cast/op_host/cast_def.cpp)|Movement / reviewed|data_movement|linear / individual|category → op_upperlimit → default_us|

模型列展示匹配环境中的模型清单。实际使用还需特征兼容，未执行时延预测。reviewed 表示项目审核的分类，未验证 910C 性能。

注册表版本 `7680ad65dc6c2e5f1c72a54640f0aaea97f1bcbd4ddf70136d117f2ca01d0c56`
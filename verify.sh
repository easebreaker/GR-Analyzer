#!/bin/sh
set -eu
python -m pytest -q
for name in M1_graph M2_profiling M3_mapping M4_features M5_training M6_prediction M7_boundary M8_parallel M9_evaluation; do
  echo "$name"
  python -m "$name.run" --demo --out "outputs/demo/${name%%_*}"
done
for name in fallback tolerance; do
  python -m "M6_prediction.$name.run" --demo --out "outputs/demo/M6/$name"
done
python train.py --demo --out outputs/integration/train
python predict.py --demo --knowledge outputs/integration/train/knowledge --out outputs/integration/predict
python plan.py --demo --knowledge outputs/integration/train/knowledge --out outputs/integration/plan
python predict.py --demo --knowledge outputs/integration/train/knowledge --onnx data/fixtures/held_out.onnx --out outputs/integration/held_out
python -m M3_mapping.run --demo --mask-links --out outputs/demo/M3-blind
python compare_onnx.py --demo --out outputs/onnx-comparison
python -m M1_graph.examples.shape_gap --out outputs/gap-input
python compare_onnx.py --config outputs/gap-input/config.json --shapes-only --out outputs/gap-comparison
python -m operator_registry.run --demo --out outputs/demo/registry
python -m operator_registry.run --input outputs/demo/M2/result.json --knowledge outputs/integration/train/knowledge --out outputs/demo/registry-weighted

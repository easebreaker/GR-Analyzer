"""Length-aware ONNX selection. Never substitute another length or graph mode."""

from pathlib import Path
from .parser import parse_graph


def path_for(config, length):
    if type(length) is not int or length <= 0:
        raise ValueError("L must be a positive integer")
    mode = config.get("graph_mode", "dynamic")
    if mode == "dynamic":
        path = config["onnx"]
    elif mode == "static":
        source = config.get("static_onnx")
        if isinstance(source, dict):
            path = source.get(str(length), source.get(length))
        elif isinstance(source, str) and "{L}" in source:
            path = source.replace("{L}", str(length))
        else:
            raise ValueError(
                "static_onnx requires a {L} pattern or a length-to-path map"
            )
    else:
        raise ValueError(f"unknown graph_mode: {mode}")
    if not path or not Path(path).is_file():
        raise FileNotFoundError(f"{mode} ONNX missing for L={length}: {path}")
    return str(path)


def load_graph(config, spec):
    path = path_for(config, spec["L"])
    return parse_graph(
        path,
        spec,
        config["stages"],
        mode=config.get("graph_mode", "dynamic"),
        length_axis=config.get("length_axis"),
    )

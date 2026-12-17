from .report import evaluate


def ablate(variants, truth, config):
    return {k: evaluate(v, truth, config) for k, v in variants.items()}

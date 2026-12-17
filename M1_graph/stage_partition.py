def partition(config):
    result = {}
    for stage, ids in config.items():
        for i in ids:
            if i in result:
                raise ValueError("duplicate stage assignment " + i)
            result[i] = stage
    return result

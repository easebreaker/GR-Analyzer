def message(features, group, width):
    if width:
        features["message_bytes"] = features["numel"] * width
    if group:
        features["group_size"] = group

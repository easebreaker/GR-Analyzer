def split(model, p):
    """The validated graph already accepts a dynamic number of independent tokens."""
    for _ in range(p):
        yield model

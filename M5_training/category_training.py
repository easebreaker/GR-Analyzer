from .dataset import environment


def matches(row, m):
    return (
        environment(row["context"]) == m["context"]
        and row["granularity"] == m["granularity"]
        and row.get("name_kind") == m.get("name_kind")
        and row["category"] == m["category"]
        and m["signature"] in (None, row["signature"])
    )


def groups(data):
    seen = set()
    for split, row in data:
        if split != "train" or row["category"] == "Unknown":
            continue
        for sig in (row["signature"], None):
            m = dict(
                signature=sig,
                name_kind=row.get("name_kind"),
                category=row["category"],
                granularity=row["granularity"],
                context=environment(row["context"]),
            )
            if str(m) in seen:
                continue
            seen.add(str(m))
            yield m, [(k, r) for k, r in data if matches(r, m)]

from collections import defaultdict, Counter
from operator_registry import registry


def signature(n):
    shapes = n["input_shapes"] + n["output_shapes"]
    return dict(
        op=n["op_type"],
        domain=n["domain"],
        attrs=n["attrs"],
        types=n["dtypes"],
        shapes=[
            (
                ["*"] + s[1:]
                if s and (i != 1 or n["op_type"] != "MatMul") and len(s) >= 2
                else s
            )
            for i, s in enumerate(shapes)
        ],
    )


def compatible(n, group, expected, synthetic):
    shapes = n["input_shapes"] + n["output_shapes"]
    return (
        not n.get("domain")
        and all(
            e.get("name_kind", "kernel") == "kernel"
            or (synthetic and e["name_kind"] == "profile")
            for e in group
        )
        and n["op_type"] in expected
        and len(group) in (1, 2)
        and group[0].get("kernel_type") == expected[n["op_type"]]
        and group[0].get("shape") == shapes
        and n.get("dtypes")
        and n["dtypes"][0]
        and all(e.get("dtype") == n["dtypes"][0] for e in group)
        and (
            len(group) == 1
            or (
                synthetic
                and group[1].get("kernel_type") == "Cast"
                and group[1].get("shape") == n["output_shapes"] * 2
            )
        )
    )


def lane(e):
    return e.get("rank"), e.get("stream")


def linked(e):
    return e.get("correlation_id") not in (None, "")


def inference_groups(events, nodes, expected, synthetic):
    """Build non-overlapping candidate groups within a single ordered trace."""
    by_id = defaultdict(list)
    for i, e in enumerate(events):
        if linked(e):
            by_id[e["correlation_id"]].append(i)
    explicit_cast = any(n["op_type"] == "Cast" for n in nodes)
    for i, e in enumerate(events):
        if e.get("kernel_type") not in expected.values():
            continue
        indices = [i]
        if (
            i + 1 < len(events)
            and events[i + 1].get("kernel_type") == "Cast"
            and synthetic
            and not explicit_cast
        ):
            tail = events[i + 1]
            if (
                not linked(e)
                or not linked(tail)
                or e["correlation_id"] == tail["correlation_id"]
            ):
                shape = e.get("shape")
                if not shape or tail.get("shape") != [shape[-1]] * 2:
                    continue
                if i + 2 < len(events) and events[i + 2].get("kernel_type") == "Cast":
                    continue
                indices.append(i + 1)
        # Opaque profiler IDs may group tasks but must not be split across owners.
        if any(
            linked(events[j])
            and not set(by_id[events[j]["correlation_id"]]).issubset(indices)
            for j in indices
        ):
            continue
        yield tuple(indices)


def match_graph(nodes, events, allow_inference=True, context=None):
    """Direct evidence takes priority. Never break ties by node/list position."""
    expected = registry().mapping_pairs(context or {})
    synthetic = (context or {}).get("synthetic") is True
    owners = defaultdict(set)
    for n in nodes:
        for source in n.get("source_ids") or []:
            if source not in (None, ""):
                owners[source].add(n["node_id"])
    ids = [e.get("event_id") for e in events]
    if len(ids) != len(set(ids)) or None in ids:
        raise ValueError("M3 requires unique normalized event IDs")
    lanes = {lane(e) for e in events}
    single = len(lanes) == 1 and None not in next(iter(lanes))
    timed = single and all(e.get("start_us") is not None for e in events)
    if timed:
        events = sorted(events, key=lambda e: e["start_us"])
    ordered = timed and all(
        a["start_us"] < b["start_us"]
        and (a.get("end_us") is None or a["end_us"] <= b["start_us"])
        for a, b in zip(events, events[1:])
    )
    disabled_reason = None
    if not allow_inference:
        disabled_reason = "inference_disabled"
    elif not single:
        disabled_reason = "missing_or_multiple_lanes"
    elif timed and not ordered:
        disabled_reason = "overlap_or_tied_start"
    links = [owners.get(e.get("correlation_id"), set()) for e in events]
    anchors = defaultdict(list)
    for i, keys in enumerate(links):
        for key in keys:
            anchors[key].append(i)

    def index_key(kind, shape, dtype):
        return (
            kind,
            tuple(tuple(d) if isinstance(d, list) else None for d in (shape or [])),
            dtype,
        )

    groups = defaultdict(list)
    if not disabled_reason:
        for g in inference_groups(events, nodes, expected, synthetic):
            e = events[g[0]]
            groups[index_key(e["kernel_type"], e.get("shape"), e.get("dtype"))].append(
                g
            )
    choices = {}
    confirmed = set()
    reasons = {}
    for n in nodes:
        key = n["node_id"]
        anchor = tuple(anchors[key])
        choices[key] = []
        if any(len(links[i]) > 1 for i in anchor):
            reasons[key] = "shared_source_id"
            continue
        direct = [events[i] for i in anchor]
        if direct and len({lane(e) for e in direct}) == 1:
            if all(e.get("start_us") is not None for e in direct):
                direct.sort(key=lambda e: e["start_us"])
            if compatible(n, direct, expected, synthetic):
                confirmed.add(key)
                choices[key] = [anchor]
        if disabled_reason:
            reasons[key] = disabled_reason
            continue
        shapes = n["input_shapes"] + n["output_shapes"]
        if any(s is None or any(type(d) != int for d in s) for s in shapes):
            reasons[key] = "incomplete_shape"
            continue
        if not n.get("dtypes") or not all(n["dtypes"]) or len(set(n["dtypes"])) != 1:
            reasons[key] = "missing_or_mixed_dtype"
            continue
        lookup = index_key(expected.get(n["op_type"]), shapes, n["dtypes"][0])
        for g in groups.get(lookup, []):
            if not set(anchor).issubset(g) or any(links[i] - {key} for i in g):
                continue
            if len(g) > 1 and not ordered:
                continue
            if compatible(n, [events[i] for i in g], expected, synthetic):
                if key in confirmed:
                    if len(g) > len(anchor):
                        # A partially linked pair is an estimate, not a confirmed pair.
                        choices[key] = [g]
                        confirmed.remove(key)
                    break
                choices[key].append(g)
        if not choices[key]:
            reasons[key] = "conflicting_link" if anchor else "no_compatible_group"

    original = {key: list(gs) for key, gs in choices.items()}
    if ordered:
        # ONNX nodes are topologically sorted. Forward and backward bounds
        # constrain dependent calls without imposing order on parallel branches.
        children = defaultdict(list)
        for n in nodes:
            for parent in n.get("dependencies", []):
                children[parent].append(n["node_id"])
        for reverse in (False, True):
            for n in reversed(nodes) if reverse else nodes:
                key = n["node_id"]
                if key in confirmed or not choices[key]:
                    continue
                adjacent = children[key] if reverse else n.get("dependencies", [])
                for other in adjacent:
                    if not original.get(other):
                        continue
                    bounds = choices[other] or original[other]
                    if reverse:
                        bound = max(g[0] for g in bounds)
                        choices[key] = [g for g in choices[key] if g[-1] < bound]
                    else:
                        bound = min(g[-1] for g in bounds)
                        choices[key] = [g for g in choices[key] if g[0] > bound]
                    if not choices[key]:
                        reasons[key] = "dependency_order_conflict"
                        break

    demand = Counter(i for gs in choices.values() for g in gs for i in g)
    result = {}
    for key, gs in choices.items():
        evidence = []
        candidates = [[events[i]["event_id"] for i in g] for g in (gs or original[key])]
        if key in confirmed:
            status = "matched"
            evidence = ["correlation_id"]
        elif len(gs) == 1 and all(demand[i] == 1 for i in gs[0]):
            status = "inferred"
            evidence = ["unique_candidate", "single_rank_stream"]
            if anchors[key]:
                evidence.append("partial_correlation_id")
            if ordered and original[key] != gs:
                evidence.append("dependency_order")
            if len(gs[0]) == 2:
                evidence.append("adjacent_cast")
        else:
            status = (
                "ambiguous"
                if gs or reasons.get(key) == "shared_source_id"
                else "unresolved"
            )
            result[key] = (
                [],
                status,
                [],
                reasons.get(key, "non_unique_assignment"),
                candidates,
            )
            continue
        group = [events[i] for i in gs[0]]
        if all(e.get("start_us") is not None for e in group):
            group.sort(key=lambda e: e["start_us"])
        result[key] = (
            group,
            status,
            evidence + ["semantics", "shape", "dtype"],
            None,
            candidates,
        )
    return result


def match(n, events, nodes, context=None):
    return match_graph(nodes, events, context=context)[n["node_id"]][:2]

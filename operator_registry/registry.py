import hashlib
import os
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from common.io import read

ROOT = Path(__file__).resolve().parent


class Registry:
    def __init__(self, catalog=None, rules=None):
        index = read(catalog or ROOT / "catalog.json")
        self.rules = read(rules or ROOT / "rules.yaml")
        self.version = hashlib.sha256(
            json.dumps([index, self.rules], sort_keys=True).encode()
        ).hexdigest()
        self.sources = index["sources"]
        self.names = defaultdict(list)
        self.cards = defaultdict(list)
        self.categories = {}
        self.aliases = {}
        self.families = set(self.rules["extractors"])
        if not set(self.rules["extractors"].values()) <= {
            None,
            "matrix",
            "elementwise",
            "data_movement",
            "indexing",
            "communication",
        }:
            raise ValueError("unimplemented feature extractor")
        for item in index["entries"]:
            if item["kind"] == "card":
                self.cards[item["name"]].append(item)
            else:
                self.names[item["kind"], item["name"]].append(item)
        for kind, groups in self.rules["local"].items():
            for category, names in groups.items():
                for name in names:
                    self.names[kind, name].append(
                        dict(
                            name=name,
                            kind=kind,
                            family=None,
                            source="project",
                            path="rules.yaml",
                        )
                    )
                    self.categories[kind, name] = category
        for kind, groups in self.rules["reviewed"].items():
            for family, classes in groups.items():
                for category, names in classes.items():
                    for name in names:
                        key = (kind, name)
                        if key in self.categories or {
                            i["family"] for i in self.names.get(key, [])
                        } != {family}:
                            raise ValueError(
                                f"missing, conflicting or changed family: {key}"
                            )
                        self.categories[key] = category
        for kind, targets in self.rules.get("aliases", {}).items():
            for name, labels in targets.items():
                if (kind, name) not in self.names:
                    raise ValueError(f"missing target {kind}/{name}")
                for alias in labels:
                    key = (kind, alias)
                    if key in self.names or key in self.aliases:
                        raise ValueError(f"ambiguous alias {alias}")
                    self.aliases[key] = name
        self.bindings = {}
        for item in self.rules.get("kernel_bindings", []):
            if not all(
                item.get(k)
                for k in (
                    "name",
                    "category",
                    "device_id",
                    "software_version",
                    "evidence",
                )
            ):
                raise ValueError(
                    "kernel binding requires name, category, device_id, software_version and evidence"
                )
            key = (item["name"], item["device_id"], item["software_version"])
            if key in self.bindings:
                raise ValueError("duplicate kernel binding")
            self.bindings[key] = item
        if (
            not set(self.categories.values()).union(
                i["category"] for i in self.bindings.values()
            )
            <= self.families
        ):
            raise ValueError("unknown performance category")
        self.folded = defaultdict(set)
        for kind, name in list(self.names) + list(self.aliases):
            if kind not in ("onnx", "fixture"):
                self.folded[kind, name.casefold()].add(
                    self.aliases.get((kind, name), name)
                )

    def source(self, item):
        src = self.sources.get(item["source"])
        return dict(
            repo=src["repo"] if src else "local",
            revision=src["revision"] if src else self.rules["version"],
            path=item["path"],
        )

    def lookup(self, name, kind="profile", context=None):
        ctx = context or {}
        label = (name or "").strip()
        if kind == "profile":
            if label.lower().startswith("aclnn"):
                kind = "aclnn"
            elif label.lower().startswith("hccl"):
                kind = "hccl_api"
            elif ("collective", label.casefold()) in self.folded:
                kind = "collective"
            elif ctx.get("synthetic") and ("fixture", label) in self.names:
                kind = "fixture"
            else:
                kind = "cann_op"
        if kind not in (
            "kernel",
            "aclnn",
            "hccl_api",
            "cann_op",
            "collective",
            "onnx",
            "directory",
            "fixture",
        ):
            raise ValueError(f"unknown name kind {kind}")
        key = kind, label
        match = "exact"
        if key in self.aliases:
            key = kind, self.aliases[key]
            match = "alias"
        elif key not in self.names:
            options = self.folded.get((kind, label.casefold()), set())
            if len(options) == 1:
                key = kind, next(iter(options))
                match = "casefold"
        records = self.names.get(key, [])
        category = self.categories.get(key)
        binding = None
        if kind == "kernel":
            binding = self.bindings.get(
                (label, ctx.get("device_id"), ctx.get("software_version"))
            )
            if binding:
                records = [dict(source="project", path="rules.yaml", family=None)]
                category = binding["category"]
        families = {r["family"] for r in records}
        family = next(iter(families)) if len(families) == 1 else None
        if not records:
            match = "unknown"
        if len(families) > 1:
            match = "ambiguous"
        canonical = key[1] if records and match != "ambiguous" else None
        candidates = set()
        if not category:
            if kind == "kernel":
                # A spelling collision is a review hint, never a cross-namespace alias.
                for namespace in ("cann_op", "collective"):
                    hint_class = self.categories.get((namespace, label))
                    if hint_class:
                        candidates.add(hint_class)
            for f in families:
                if f in self.rules["family_candidates"]:
                    candidates.add(self.rules["family_candidates"][f])
            hint = label.casefold().replace("_", "")
            for c, tokens in self.rules["name_candidates"].items():
                if any(t in hint for t in tokens):
                    candidates.add(c)
        extractor = self.rules["extractors"].get(category)
        cards = self.cards.get(canonical, []) if kind == "cann_op" else []
        return dict(
            raw_name=name,
            name_kind=kind,
            standard_name=canonical,
            match=match,
            aliases=self.rules.get("aliases", {}).get(kind, {}).get(canonical, []),
            official_category=family,
            sources=[self.source(r) for r in records],
            platforms=sorted({p for r in records for p in r.get("platforms", [])}),
            knowledge_cards=[
                dict(
                    self.source(r),
                    platforms=r["platforms"],
                    mentions=r["mentions"],
                    status=r["status"],
                )
                for r in cards
            ],
            binding_evidence=binding["evidence"] if binding else None,
            category=category or "Unknown",
            extractor=extractor,
            classification_status=(
                "reviewed" if category else "candidate" if candidates else "unknown"
            ),
            candidate_categories=sorted(candidates),
            model_policy=(
                "linear/polynomial/forest CV"
                if extractor
                else "reserved" if category else None
            ),
            fallback=(["category"] if extractor else [])
            + ["op_upperlimit", "default_us"],
        )

    def mapping_pairs(self, context):
        if context.get("synthetic") is True:
            return dict(self.rules["synthetic_pairs"])
        pairs = {}
        for (name, device, version), entry in self.bindings.items():
            if device != context.get("device_id") or version != context.get(
                "software_version"
            ):
                continue
            op = entry.get("onnx_op")
            if not op:
                continue
            if op in pairs:
                raise ValueError(f"ambiguous mapping policy: {op}")
            if self.categories.get(("onnx", op)) != entry["category"]:
                raise ValueError("mapping category mismatch")
            pairs[op] = name
        return pairs

    def feature_row(self, row, training=False):
        """Normalize only within a namespace. Explicit candidates are never training categories."""
        if row["granularity"] not in ("op", "kernel"):
            return row
        kind = row.get("name_kind") or (
            "onnx"
            if row["granularity"] == "op"
            else ("profile" if row["context"].get("synthetic") else "kernel")
        )
        info = self.lookup(row["signature"], kind, row["context"])
        if row.get("registry_version") not in (None, self.version):
            raise ValueError("feature registry mismatch")
        if row.get("classification_status") in ("candidate", "unknown"):
            return dict(row, category="Unknown")
        if info["classification_status"] == "reviewed" and info["extractor"]:
            return dict(
                row,
                signature=info["standard_name"],
                category=info["category"],
                name_kind=info["name_kind"],
            )
        # Legacy prediction clients may supply a trusted workload class for L2 only.
        if (
            not training
            and "classification_status" not in row
            and "name_kind" not in row
            and row.get("category") in self.families
            and not info["standard_name"]
        ):
            return row
        return dict(row, category="Unknown", name_kind=info["name_kind"])


@lru_cache(maxsize=1)
def registry():
    return Registry(
        os.environ.get("GR_OPERATOR_CATALOG"), os.environ.get("GR_OPERATOR_RULES")
    )


def lookup(name, kind="profile", context=None):
    return registry().lookup(name, kind, context)

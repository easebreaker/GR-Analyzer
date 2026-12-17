"""Build the offline name index from a pinned subset of CANN metadata."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

import yaml
from common.io import read, write

ROOT = Path(__file__).resolve().parent


def parse_file(repo, path, text):
    def entry(kind, name, family, **extra):
        return dict(
            kind=kind, name=name, family=family, source=repo, path=path, **extra
        )

    if path.endswith("/op_list.md"):
        for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", text, re.S | re.I):
            cells = re.findall(r"<td\b[^>]*>(.*?)</td>", row, re.S | re.I)
            if len(cells) < 2:
                continue
            family, name = [re.sub("<[^>]*>", "", s).strip() for s in cells[:2]]
            if re.fullmatch(r"[\w.-]+", name):
                yield entry("directory", name, family)
    elif path.endswith("/op_api_list.md"):
        for line in text.splitlines():
            m = re.match(r"\s*\|\s*\[([^]]+)\]\(\.\./\.\./([^/]+)/([^/]+)/", line)
            if m:
                for api in re.findall(r"\baclnn[A-Za-z0-9_]+", m[1]):
                    yield entry("aclnn", api, m[2], directory=m[3])
    elif path.endswith("_def.cpp"):
        code = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)
        ops = re.findall(r"\bOP_ADD\s*\(\s*(\w+)\s*\)", code)
        for name in ops:
            # File-level target literals are only attributable in single-op files.
            targets = (
                sorted(
                    set(
                        re.findall(r'\bAddConfig\s*\(\s*"([^"]+)"', code)
                        + re.findall(r"\bDAV_\d+\b", code)
                    )
                )
                if len(ops) == 1
                else []
            )
            family, directory = path.split("/")[:2]
            yield entry("cann_op", name, family, directory=directory, platforms=targets)
    elif repo == "cannbot-knowledge":
        header = yaml.safe_load(text.split("---", 2)[1])
        if header.get("type") == "Operator":
            yield entry(
                "card",
                header["title"].split()[0],
                None,
                platforms=header.get("platforms", []),
                status=header.get("status"),
                mentions=re.findall(r"\baclnn\w+", header.get("description", "")),
                references=header.get("sources", []),
            )
    elif repo == "hccl":
        if path.endswith("hccl.h") and "ops_proto" in path:
            for name in re.findall(r"\bREG_OP\((\w+)\)", text):
                yield entry("cann_op", name, None)
        elif path.endswith(".h"):
            for name in re.findall(r"\bHcclResult\s+(Hccl\w+)\s*\(", text):
                yield entry("hccl_api", name, None)
        else:
            match = re.search(r"集合通信算子(\w+)的操作接口", text)
            if match:
                yield entry(
                    "collective",
                    match[1],
                    "集合通信",
                    api=Path(path).stem,
                    platforms=re.findall(r"^- (.+?)：支持\s*$", text, re.M),
                )


def build(root, sources, fetch=False):
    records = []
    for repo, src in sources.items():
        for path, expected in src["paths"].items():
            file = root / repo / path
            if fetch and not file.exists():
                url = f"https://raw.githubusercontent.com/hicann/{repo}/{src['revision']}/{path}"
                with urlopen(url, timeout=45) as response:
                    data = response.read()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"hash mismatch: {path}")
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(data)
            data = file.read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"hash mismatch: {path}")
            found = list(parse_file(repo, path, data.decode("utf-8-sig")))
            if not found:
                raise ValueError(f"unrecognized source format: {file}")
            records.extend(found)
    return records


def scan_opp(root, version):
    """Observations from local OPP metadata stay outside the trusted registry."""
    if not root.is_dir() or not version:
        raise ValueError("provide OPP directory and version")
    for file in sorted(root.rglob("*ops-info*.json")):
        if not file.is_file():
            continue
        content = read(file)
        for name, info in content.items():
            if not isinstance(info, dict) or not any(
                k in info for k in ("input0", "output0", "opFile", "opInterface")
            ):
                continue
            yield dict(
                kind="cann_op",
                name=name,
                source="local_opp",
                path=str(file.relative_to(root)),
                revision=version,
                platform_directory=file.parent.name,
                status="candidate",
                op_file=info.get("opFile"),
                interface=info.get("opInterface"),
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/catalog"))
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--opp", type=Path)
    p.add_argument("--opp-version")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.opp:
        if args.out.resolve() == (ROOT / "catalog.json").resolve():
            p.error("write OPP observations separately")
        rows = list(scan_opp(args.opp, args.opp_version))
        write(args.out, rows)
    else:
        sources = read(ROOT / "sources.json")
        rows = build(args.root, sources, args.fetch)
        write(args.out, dict(schema_version="0.1", sources=sources, entries=rows))
    print(dict(Counter(r["kind"] for r in rows)))


if __name__ == "__main__":
    main()

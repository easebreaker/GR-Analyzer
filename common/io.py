import json, time, tempfile, os, csv, uuid
from pathlib import Path
from .schemas import VERSION


def read(path):
    p = Path(path)
    with p.open(encoding="utf-8-sig") as f:
        if p.suffix in (".yaml", ".yml"):
            import yaml

            return yaml.safe_load(f)
        if p.suffix == ".csv":
            return list(csv.DictReader(f))
        return json.load(f)


def write(path, obj):
    p = Path(path)
    p.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=p.parent, delete=False, encoding="utf8"
    ) as f:
        try:
            if p.suffix == ".csv":
                writer = csv.DictWriter(
                    f, fieldnames=list(dict.fromkeys(k for row in obj for k in row))
                )
                writer.writeheader()
                for row in obj:
                    writer.writerow(
                        {
                            k: json.dumps(v) if isinstance(v, (list, dict)) else v
                            for k, v in row.items()
                        }
                    )
            elif p.suffix == ".md":
                f.write(obj)
            else:
                json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        except Exception:
            os.unlink(f.name)
            raise
    os.replace(f.name, p)


def report(out, result, source, start, synthetic=True, metrics=None, warnings=None):
    out = Path(out)
    if not isinstance(result, dict):
        result = {"results": result}
    meta = dict(
        schema_version=VERSION,
        run_id=result.get("run_id") or uuid.uuid4().hex,
        synthetic=synthetic,
    )
    write(out / "result.json", {**result, **meta})
    write(
        out / "report.json",
        dict(
            **meta,
            source=str(source),
            data_type="synthetic" if synthetic else "real",
            elapsed_s=time.perf_counter() - start,
            metrics=metrics or {},
            warnings=warnings or [],
            errors=[]
        ),
    )

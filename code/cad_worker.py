"""Execute ONE CadQuery script in an isolated process and export its result.

Usage: python cad_worker.py <code.py> <out_prefix> [mem_limit_gb]
Writes <out_prefix>.json (status + B-rep stats) and, on success, <out_prefix>.stl.
Called by execute.py via subprocess with a wall-clock timeout; the code is
model output, so it runs in its own process, in a scratch cwd, with a memory cap.
"""
import json
import os
import sys
import tempfile
import traceback


def limit_memory(gb):
    try:
        import resource
        b = int(gb * 1024 ** 3)
        resource.setrlimit(resource.RLIMIT_AS, (b, b))
    except Exception:
        pass


def to_shape(r, cq):
    if isinstance(r, cq.Workplane):
        shapes = [o for o in r.vals() if isinstance(o, cq.Shape)]
        if not shapes:
            raise ValueError("Workplane r contains no shapes")
        return shapes[0] if len(shapes) == 1 else cq.Compound.makeCompound(shapes)
    if isinstance(r, cq.Assembly):
        return r.toCompound()
    if isinstance(r, cq.Shape):
        return r
    raise TypeError(f"r has unsupported type {type(r).__name__}")


def main():
    code_path, out_prefix = sys.argv[1], sys.argv[2]
    mem_gb = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
    out_prefix = os.path.abspath(out_prefix)
    res = {"status": "error", "stage": "start"}
    try:
        with open(code_path, encoding="utf-8") as f:
            code = f.read()
        limit_memory(mem_gb)
        import cadquery as cq
        res["stage"] = "exec"
        g = {"__name__": "__cadcoder__", "show_object": lambda *a, **k: None}
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:  # swallow any files the script writes
            os.chdir(tmp)
            try:
                exec(compile(code, "<generated>", "exec"), g)
            finally:
                os.chdir(cwd)
        if "r" not in g:
            res.update(status="no_r", error="script finished but variable r is undefined")
            raise SystemExit
        res["stage"] = "shape"
        shape = to_shape(g["r"], cq)
        solids = shape.Solids()
        bb = shape.BoundingBox()
        res.update(
            brep_valid=bool(shape.isValid()),
            n_solids=len(solids), n_faces=len(shape.Faces()), n_edges=len(shape.Edges()),
            volume=float(shape.Volume()),
            bbox=[bb.xlen, bb.ylen, bb.zlen],
        )
        if res["n_solids"] == 0 or res["volume"] <= 1e-12:
            res.update(status="empty", error="no solid volume")
            raise SystemExit
        res["stage"] = "export"
        diag = max((bb.xlen ** 2 + bb.ylen ** 2 + bb.zlen ** 2) ** 0.5, 1e-9)
        cq.exporters.export(shape, out_prefix + ".stl", tolerance=1e-3 * diag, angularTolerance=0.1)
        res["status"] = "ok"
    except SystemExit:
        pass
    except MemoryError:
        res.update(status="error", error="MemoryError")
    except BaseException as e:  # noqa: BLE001 — record every failure kind
        res.update(status="error", error=f"{type(e).__name__}: {e}"[:500],
                   traceback=traceback.format_exc()[-1500:])
    with open(out_prefix + ".json", "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()

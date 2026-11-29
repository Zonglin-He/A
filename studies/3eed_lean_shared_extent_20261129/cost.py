"""Measure matched geometry latency and active candidate-generator code surface."""
import ast
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from experiment import HERE, RUN, archive, digest, lock, read, write
from qwen_cache import get_replies, input_key


def scope_files(lean_pool, baseline):
    from binding import depth_windows
    import hierarchy

    return {"lean": (Path(lean_pool.__code__.co_filename), Path(depth_windows.__code__.co_filename)),
            "baseline": (Path(baseline.__code__.co_filename), Path(hierarchy.__file__))}


def trace_scope(call, files, visited):
    files = {str(p) for p in files}

    def trace(frame, event, _):
        name = frame.f_code.co_filename
        if event == "call":
            return trace if name in files else None
        if event == "line":
            visited.add((name, frame.f_lineno))
        return trace

    sys.settrace(trace)
    try:
        call()
    finally:
        sys.settrace(None)


def run():
    lock()
    archive.configure_features(False)
    from lean import pool
    import geometry_trial

    def base(frame, replies):
        return geometry_trial.pool(frame, replies, arm="extent")

    methods = {"baseline": base, "lean": pool}
    paths = scope_files(pool, geometry_trial.pool)
    visited = {key:set() for key in methods}
    queue = tuple(f"{p}-val" for p in archive.PLATFORMS)
    replies, _ = get_replies(queue)
    measurements = {}
    for platform in archive.PLATFORMS:
        rows = read(archive.TABLE/"inputs"/f"{platform}-val.json")
        bounds = {"baseline":[], "lean":[]}
        for i,k in enumerate(np.linspace(0,len(rows)-1,40,dtype=int)):
            frame = rows[k]["frame"]
            cached = replies[input_key(frame)]
            order = ("baseline","lean") if i % 2 else ("lean","baseline")
            for key in order:
                call = methods[key]
                start = perf_counter()
                call(frame,cached)
                bounds[key].append((perf_counter() - start)*1000)
            for key,call in methods.items():
                trace_scope(lambda: call(frame,cached),paths[key],visited[key])
        measurements[platform]={key:dict(n=len(v),p50_ms=float(np.median(v)),p90_ms=float(np.quantile(v,.9)))
                                for key,v in bounds.items()}
    complexity = {}
    branches = (ast.If, ast.IfExp, ast.For, ast.While, ast.Try, ast.Match,
                ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
    for key,line_set in visited.items():
        controls = {(str(p),node.lineno) for p in paths[key] for node in ast.walk(ast.parse(p.read_text()))
                    if isinstance(node,branches)} & line_set
        complexity[key]=dict(active_lines=len(line_set), active_control_lines=len(controls),
                            files={str(p.relative_to(HERE.parents[1])):sum(n==str(p) for n,_ in line_set)
                                   for p in paths[key]})
    write(RUN/"cost.json",dict(lock=digest(RUN/"lock.json"),queries=120,timing=measurements,complexity=complexity))
    print("Geometry cost and executed code surface measured.",flush=True)


if __name__=="__main__":
    run()

"""Static import graph of the project's .py files (read-only). Output: imports.json"""
import ast, json, re, sys
from pathlib import Path
ROOT = Path(r"C:\Users\farre\tennis-stringing-robot")
SKIP = {".venv", "mujoco_menagerie", "__pycache__"}
files = [p for p in ROOT.rglob("*.py") if not (set(p.relative_to(ROOT).parts) & SKIP)]
by_stem = {}
for p in files:
    by_stem.setdefault(p.stem, []).append(p)
def rel(p): return p.relative_to(ROOT).as_posix()
def archived(p): return rel(p).split("/")[0] in ("backups", "milestones")
graph, unresolved = {}, {}
for p in files:
    src = p.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        graph[rel(p)] = {"error": "syntax"}; continue
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            names.add(n.module.split(".")[0])
        elif isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "import_module" and n.args and isinstance(n.args[0], ast.Constant):
            names.add(str(n.args[0].value).split(".")[0])
    # folder names mentioned in sys.path lines
    hint_dirs = {p.parent}
    for line in src.splitlines():
        if "sys.path" in line:
            for lit in re.findall(r'"([^"]+)"', line):
                for base in (p.parent, p.parent.parent, ROOT, p.parent / "diagnostics"):
                    d = base / lit
                    if d.is_dir(): hint_dirs.add(d.resolve())
            if "HERE.parent)" in line or "parent.parent)" in line.replace(" ", ""):
                hint_dirs.add(p.parent.parent)
    deps = []
    for nm in sorted(names):
        c = by_stem.get(nm)
        if not c: continue
        c = [x for x in c if x != p]
        if not c: continue
        pick = [x for x in c if x.parent.resolve() in {h.resolve() for h in hint_dirs}]
        if not pick:
            live = [x for x in c if archived(x) == archived(p)]
            pick = live if len(live) == 1 else live or c
        deps.append({"name": nm, "files": [rel(x) for x in pick], "ambiguous": len(pick) > 1})
    graph[rel(p)] = {"deps": deps, "size": p.stat().st_size}
rev = {}
for f, g in graph.items():
    for d in g.get("deps", []):
        for t in d["files"]:
            rev.setdefault(t, set()).add(f)
for f in graph:
    graph[f]["imported_by"] = sorted(rev.get(f, []))
json.dump(graph, open(Path(__file__).parent / "imports.json", "w"), indent=1)
def closure(entry):
    seen, st = set(), [entry]
    while st:
        f = st.pop()
        if f in seen or f not in graph: continue
        seen.add(f)
        for d in graph[f].get("deps", []):
            st += d["files"]
    return sorted(seen)
for e in sys.argv[1:]:
    c = closure(e)
    print(f"== {e}: {len(c)} files"); print("\n".join("   " + x for x in c))

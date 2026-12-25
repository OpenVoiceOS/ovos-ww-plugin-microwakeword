#!/usr/bin/env python3
"""Compare the README and docs/ with the source files. Standard library only."""
import ast
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "ovos_ww_plugin_microwakeword"
# hotwords keys that the listener reads, not the plugin
LISTENER_KEYS = {"module", "listen"}

errors = []


def check(ok, message):
    if not ok:
        errors.append(message)


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def functions(tree, class_name):
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    return {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}


def signature(function):
    args = function.args.args[1:]
    defaults = [None] * (len(args) - len(function.args.defaults)) + function.args.defaults
    return [a.arg if d is None else f"{a.arg}={ast.unparse(d).replace(chr(39), chr(34))}"
            for a, d in zip(args, defaults)]


def table_rows(text, header):
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(header)), None)
    if start is None:
        errors.append(f"no table with header {header}")
        return []
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


project = tomllib.loads(read("pyproject.toml"))["project"]
entry_points = project["entry-points"]["opm.wake_word"]
init_source = read(f"{PACKAGE}/__init__.py")
init_tree = ast.parse(init_source)
engine_tree = ast.parse(read(f"{PACKAGE}/inference.py"))
pages = {p: read(p) for p in ["README.md"] + sorted(f"docs/{f.name}" for f in (ROOT / "docs").glob("*.md"))}

# configuration keys and defaults
code_keys = {}
for node in ast.walk(init_tree):
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "self.config.get":
        code_keys[node.args[0].value] = node.args[1] if len(node.args) > 1 else None
documented = {}
for key, default, _ in table_rows(pages["README.md"], "| Key | Default |"):
    documented[key.strip("`")] = default
check(set(documented) == set(code_keys), f"config keys: README {sorted(documented)}, code {sorted(code_keys)}")
for key, node in code_keys.items():
    if node is None:
        expected = "not set"
    elif isinstance(node, ast.Constant):
        expected = f"`{node.value}`"
    else:
        check(ast.unparse(node) == "self.key_phrase.lower().replace(' ', '_')",
              f"default of {key} changed: {ast.unparse(node)}")
        expected = "the entry name"
    check(documented.get(key) == expected, f"default of {key}: README {documented.get(key)}, code {expected}")
print(f"config keys compared: {len(code_keys)}")

# class signatures and public methods
plugin = functions(init_tree, "MicroWakeWordPlugin")
engine = functions(engine_tree, "MicroWakeWordEngine")
for name, methods in (("MicroWakeWordPlugin", plugin), ("MicroWakeWordEngine", engine)):
    text = f"`{name}({', '.join(signature(methods['__init__']))})`"
    check(text in pages["docs/python.md"], f"docs/python.md lacks {text}")
documented_methods = re.findall(r"^\| `(\w+)\((.*?)\)`", pages["docs/python.md"], re.M)
for method, arguments in documented_methods:
    function = plugin.get(method) or engine.get(method)
    check(function is not None and arguments == ", ".join(signature(function)),
          f"docs/python.md: method {method}({arguments}) differs from the source")
print(f"signatures compared: 2, methods compared: {len(documented_methods)}")

# ESPHome models, from the module docstring
line = " ".join(ast.get_docstring(init_tree).split())
supported = re.search(r"Supported models: (.*?), and any", line).group(1)
both, v2_only = re.fullmatch(r"(.*) \(v1 and v2\), (\w+) \(v2\)", supported).groups()
code_models = {name: ["yes", "yes"] for name in both.split(", ")}
code_models[v2_only] = ["no", "yes"]
doc_models = {r[0].strip("`"): r[1:] for r in table_rows(pages["docs/models.md"], "| `model_name` | v1 | v2 |")}
check(doc_models == code_models, f"models: page {doc_models}, code {code_models}")
print(f"models compared: {len(code_models)}")

# addresses and cache
base = next(n.value.value for n in init_tree.body
            if isinstance(n, ast.Assign) and n.targets[0].id == "_ESPHOME_BASE")
for url in (f"{base}/<model_name>.tflite", f"{base}/v2/<model_name>.tflite"):
    check(url in pages["docs/models.md"], f"docs/models.md lacks {url}")
folder = re.search(r'join\(xdg_data_home\(\), "(\w+)"\)', init_source).group(1)
digest = re.search(r"hexdigest\(\)\[:(\d+)\]", init_source).group(1)
timeout = re.search(r"timeout=(\d+)", init_source).group(1)
for text in (f"$XDG_DATA_HOME/{folder}/", f"~/.local/share/{folder}/",
             f"first {digest} characters", f"timeout of {timeout} seconds"):
    check(text in pages["docs/models.md"], f"docs/models.md lacks: {text}")
print("addresses compared: 2, cache facts compared: 4")

# JSON blocks, install lines and Python blocks
counts = {"json": 0, "install": 0, "python": 0}
for name, text in pages.items():
    for block in re.findall(r"^```json\n(.*?)^```", text, re.M | re.S):
        counts["json"] += 1
        config = json.loads(block)
        for entry_name, entry in config["hotwords"].items():
            check(entry["module"] in entry_points, f"{name}: unknown module {entry['module']}")
            unknown = set(entry) - set(code_keys) - LISTENER_KEYS
            check(not unknown, f"{name}: unknown keys {sorted(unknown)}")
            check(" " not in entry_name, f"{name}: entry name with a space: {entry_name}")
        wake_word = config.get("listener", {}).get("wake_word")
        check(wake_word in config["hotwords"], f"{name}: wake_word {wake_word} has no entry")
    for package in re.findall(r"^uv pip install --prerelease=allow (\S+)$", text, re.M):
        counts["install"] += 1
        check(package == project["name"], f"{name}: install line names {package}")
    for block in re.findall(r"^```python\n(.*?)^```", text, re.M | re.S):
        counts["python"] += 1
        for node in ast.walk(ast.parse(block)):
            if isinstance(node, ast.ImportFrom):
                path = node.module.replace(".", "/")
                path = f"{path}/__init__.py" if (ROOT / path).is_dir() else f"{path}.py"
                classes = {n.name for n in ast.parse(read(path)).body if isinstance(n, ast.ClassDef)}
                for alias in node.names:
                    check(alias.name in classes, f"{name}: {node.module} has no class {alias.name}")
check(counts["install"] > 0, "no install line found")
print(f"json blocks: {counts['json']}, install lines: {counts['install']}, python blocks: {counts['python']}")

for error in errors:
    print(f"FAIL: {error}")
print(f"differences: {len(errors)}")
sys.exit(1 if errors else 0)

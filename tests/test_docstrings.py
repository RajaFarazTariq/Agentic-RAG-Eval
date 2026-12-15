"""Every module, and every public function, class and method of the project code, says what it does."""

import ast

from src.config import PROJECT_ROOT

CODE = sorted([*PROJECT_ROOT.glob("src/*.py"), *PROJECT_ROOT.glob("scripts/*.py"), PROJECT_ROOT / "app.py"])


def undocumented(path):
    """The module and its public module- and class-level definitions that have no docstring.

    A script's main() is left out: its module's docstring says how to run it.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    missing = [] if path.stem == "__init__" or ast.get_docstring(tree) else ["(module)"]
    definitions = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            definitions.append(node)
            if isinstance(node, ast.ClassDef):
                definitions += [item for item in node.body if isinstance(item, ast.FunctionDef)]
    return missing + [f"{node.name} (line {node.lineno})" for node in definitions
                      if not node.name.startswith("_") and node.name != "main" and not ast.get_docstring(node)]


def test_the_project_code_has_docstrings():
    assert len(CODE) > 30
    missing = {path.relative_to(PROJECT_ROOT).as_posix(): undocumented(path) for path in CODE}
    assert {path: names for path, names in missing.items() if names} == {}


def test_a_missing_docstring_is_found(tmp_path):
    path = tmp_path / "x.py"
    path.write_text('def main():\n    pass\n\n\nclass A:\n    """Has one."""\n\n    def go(self):\n        pass\n'
                    "\n\ndef _private():\n    pass\n", encoding="utf-8")
    assert undocumented(path) == ["(module)", "go (line 8)"]

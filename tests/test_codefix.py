import json
import shutil
import subprocess

import pytest

from miner import codefix

FORBIDDEN_WINDOW = json.dumps({"error": "validation_failed", "failures": [
    {"stage": "static_analysis", "rule": "FORBIDDEN_IDENTIFIER", "detail": "window at line 3"}]})
EXPONENT = json.dumps({"error": "validation_failed", "failures": [
    {"stage": "parse", "rule": "PARSE_ERROR",
     "detail": "Illegal expression. Wrap left hand side or entire exponentiation in parentheses. (3:12)"}]})


def node_check(source: str) -> bool:
    node = shutil.which("node")
    if node is None:
        return True
    result = subprocess.run([node, "--input-type=module", "--check"], input=source, text=True, capture_output=True)
    return result.returncode == 0


def test_renames_a_declared_window_everywhere_it_is_the_binding():
    source = (
        "export default function generate(THREE) {\n"
        "  const group = new THREE.Group();\n"
        "  const window = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 0.1), glass);\n"
        "  window.position.set(0, 1, 0);\n"
        "  const parts = { window, door: 1, window2: window };\n"
        "  parts.window = window; // window stays in comments\n"
        "  const label = 'window'; const t = `window ${1}`;\n"
        "  group.add(window);\n"
        "  return group;\n"
        "}\n"
    )
    fixed = codefix.fix(source, FORBIDDEN_WINDOW)
    assert fixed is not None
    assert "const windowPart = new THREE.Mesh" in fixed
    assert "windowPart.position.set" in fixed
    assert "{ window: windowPart, door: 1, window2: windowPart }" in fixed
    assert "parts.window = windowPart; // window stays in comments" in fixed
    assert "'window'" in fixed and "`window ${1}`" in fixed
    assert "group.add(windowPart)" in fixed
    assert node_check(fixed)


def test_renames_parameters_and_picks_a_fresh_name():
    source = (
        "export default function generate(THREE) {\n"
        "  const windowPart = 1;\n"
        "  function pane(window, w) { return window.clone(); }\n"
        "  const f = (window) => window.scale.x;\n"
        "  const g = window => window.scale.y;\n"
        "  return pane(new THREE.Group(), windowPart);\n"
        "}\n"
    )
    fixed = codefix.fix(source, FORBIDDEN_WINDOW)
    assert fixed is not None
    assert "function pane(windowPart2, w) { return windowPart2.clone(); }" in fixed
    assert "(windowPart2) => windowPart2.scale.x" in fixed
    assert "windowPart2 => windowPart2.scale.y" in fixed
    assert "const windowPart = 1;" in fixed
    assert node_check(fixed)


def test_leaves_a_real_global_alone():
    source = "export default function generate(THREE) {\n  const r = window.devicePixelRatio;\n  return new THREE.Group();\n}\n"
    assert codefix.fix(source, FORBIDDEN_WINDOW) is None


def test_other_forbidden_names_only_when_reported():
    source = "export default function generate(THREE) {\n  const self = new THREE.Group();\n  return self;\n}\n"
    report = json.dumps({"failures": [{"rule": "FORBIDDEN_IDENTIFIER", "detail": "self at line 2"}]})
    fixed = codefix.fix(source, report)
    assert fixed is not None and "const selfPart = new THREE.Group();" in fixed and "return selfPart;" in fixed
    assert codefix.fix(source, FORBIDDEN_WINDOW) is None


@pytest.mark.parametrize(("before", "after"), [
    ("const y = -x ** 2;", "const y = -(x ** 2);"),
    ("const y = Math.exp(-t ** 2 / 0.5);", "const y = Math.exp(-(t ** 2) / 0.5);"),
    ("const y = -Math.sin(a) ** 3;", "const y = -(Math.sin(a) ** 3);"),
    ("const y = -(a + b) ** 2;", "const y = -((a + b) ** 2);"),
    ("const y = -arr[i].v ** 2;", "const y = -(arr[i].v ** 2);"),
    ("const y = -x ** y ** 2;", "const y = -(x ** y ** 2);"),
    ("const y = 1 + -x ** 0.5 * 2;", "const y = 1 + -(x ** 0.5) * 2;"),
    ("const y = 3 * (-u ** 2 + 1);", "const y = 3 * (-(u ** 2) + 1);"),
    ("return -k ** 2;", "return -(k ** 2);"),
])
def test_wraps_unary_bases(before, after):
    source = f"export default function generate(THREE) {{\n  const x = 2, t = 1, a = 1, b = 1, i = 0, u = 1, k = 1;\n  const arr = [{{v: 1}}];\n  {before}\n  return new THREE.Group();\n}}\n"
    if before.startswith("return"):
        source = source.replace("  return new THREE.Group();\n", "")
    fixed = codefix.fix(source, EXPONENT)
    assert fixed is not None and after in fixed
    assert node_check(fixed)


@pytest.mark.parametrize("line", [
    "const y = a - b ** 2;",
    "const y = x ** -2;",
    "const y = (-x) ** 2;",
    "const y = a / -2;",
])
def test_valid_exponents_are_untouched(line):
    source = f"export default function generate(THREE) {{\n  const a = 1, b = 2, x = 3;\n  {line}\n  return new THREE.Group();\n}}\n"
    assert codefix.fix(source, EXPONENT) is None


def test_unreported_rules_and_bad_input_change_nothing():
    source = "export default function generate(THREE) {\n  const window = 1; const y = -window ** 2;\n  return y;\n}\n"
    assert codefix.fix(source, json.dumps({"failures": [{"rule": "EXECUTION_THREW", "detail": "boom"}]})) is None
    assert codefix.fix(source, "not json") is None
    both = json.dumps({"failures": json.loads(FORBIDDEN_WINDOW)["failures"] + json.loads(EXPONENT)["failures"]})
    fixed = codefix.fix(source, both)
    assert fixed is not None and "const windowPart = 1; const y = -(windowPart ** 2);" in fixed
    assert codefix.fix("const s = 'unterminated", FORBIDDEN_WINDOW) is None


def test_deterministic():
    source = "export default function generate(THREE) {\n  const window = 1;\n  return -window ** 2;\n}\n"
    report = json.dumps({"failures": json.loads(FORBIDDEN_WINDOW)["failures"] + json.loads(EXPONENT)["failures"]})
    assert codefix.fix(source, report) == codefix.fix(source, report)

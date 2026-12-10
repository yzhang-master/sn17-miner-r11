from __future__ import annotations

import json
import re
from dataclasses import dataclass

FORBIDDEN = frozenset({
    "eval", "Function", "setTimeout", "setInterval", "setImmediate", "queueMicrotask", "fetch", "XMLHttpRequest",
    "WebSocket", "document", "window", "navigator", "localStorage", "sessionStorage", "indexedDB",
    "OffscreenCanvas", "HTMLCanvasElement", "crypto", "Date", "performance", "Proxy", "Reflect", "WeakRef",
    "FinalizationRegistry", "SharedArrayBuffer", "Atomics", "Worker", "process", "module", "global", "globalThis",
    "self", "require",
})
EXPONENT_MESSAGE = "Wrap left hand side or entire exponentiation in parentheses"

_PUNCT = sorted(
    "... >>>= **= ?.  => === !== <<= >>= >>> ** ++ -- && || ?? == != <= >= << >> += -= *= /= %= &= |= ^= "
    "{ } ( ) [ ] ; , < > + - * / % & | ^ ! ~ ? : = . @ #".split(),
    key=len, reverse=True,
)
_IDENT = re.compile(r"[A-Za-z_$][\w$]*")
_NUMBER = re.compile(r"(?:0[xX][\da-fA-F_]+|0[oO][0-7_]+|0[bB][01_]+|(?:\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?\d+)?)n?")
_EXPRESSION_KEYWORDS = frozenset({
    "return", "typeof", "instanceof", "in", "of", "new", "delete", "void", "throw", "case", "do", "else", "yield",
    "await",
})
_BLOCK_KEYWORDS = frozenset({"if", "for", "while", "switch", "catch", "with", "return", "typeof", "void", "delete",
                             "await", "new", "in", "of", "instanceof", "case", "throw"})
_DECLARERS = frozenset({"const", "let", "var", "function", "class"})
_UNARY_WORDS = frozenset({"typeof", "void", "delete", "await"})


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    start: int
    end: int


def _ends_expression(token: Token | None) -> bool:
    if token is None:
        return False
    if token.kind == "word":
        return token.text not in _EXPRESSION_KEYWORDS
    if token.kind in ("num", "str"):
        return True
    return token.text in (")", "]", "}", "++", "--")


def tokenize(source: str) -> list[Token] | None:
    tokens: list[Token] = []
    i, n = 0, len(source)
    while i < n:
        c = source[i]
        if c.isspace():
            i += 1
        elif source.startswith("//", i):
            j = source.find("\n", i)
            i = n if j < 0 else j
        elif source.startswith("/*", i):
            j = source.find("*/", i + 2)
            if j < 0:
                return None
            i = j + 2
        elif c in "'\"":
            j = i + 1
            while j < n and source[j] != c:
                if source[j] == "\\":
                    j += 1
                elif source[j] == "\n":
                    return None
                j += 1
            if j >= n:
                return None
            tokens.append(Token("str", source[i : j + 1], i, j + 1))
            i = j + 1
        elif c == "`":
            j = _template_end(source, i)
            if j is None:
                return None
            tokens.append(Token("str", source[i:j], i, j))
            i = j
        elif c == "/" and not _ends_expression(tokens[-1] if tokens else None):
            j = _regex_end(source, i)
            if j is None:
                return None
            tokens.append(Token("str", source[i:j], i, j))
            i = j
        elif (m := _IDENT.match(source, i)) is not None:
            tokens.append(Token("word", m.group(), i, m.end()))
            i = m.end()
        elif c.isdigit() or (c == "." and i + 1 < n and source[i + 1].isdigit()):
            m = _NUMBER.match(source, i)
            if m is None or m.end() == i:
                return None
            tokens.append(Token("num", m.group(), i, m.end()))
            i = m.end()
        else:
            for p in _PUNCT:
                if source.startswith(p, i):
                    tokens.append(Token("punct", p, i, i + len(p)))
                    i += len(p)
                    break
            else:
                return None
    return tokens


def _template_end(source: str, i: int) -> int | None:
    j, n, depth = i + 1, len(source), 0
    while j < n:
        c = source[j]
        if c == "\\":
            j += 2
            continue
        if depth == 0:
            if c == "`":
                return j + 1
            if source.startswith("${", j):
                depth, j = 1, j + 2
                continue
        else:
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c in "'\"`":
                return None
        j += 1
    return None


def _regex_end(source: str, i: int) -> int | None:
    j, n, in_class = i + 1, len(source), False
    while j < n:
        c = source[j]
        if c == "\\":
            j += 2
            continue
        if c == "\n":
            return None
        if c == "[":
            in_class = True
        elif c == "]":
            in_class = False
        elif c == "/" and not in_class:
            j += 1
            while j < n and (source[j].isalnum() or source[j] == "_"):
                j += 1
            return j
        j += 1
    return None


def _matches(tokens: list[Token]) -> dict[int, int] | None:
    pairs, stack = {}, []
    for k, t in enumerate(tokens):
        if t.kind != "punct":
            continue
        if t.text in "([{":
            stack.append(k)
        elif t.text in ")]}":
            if not stack or tokens[stack[-1]].text + t.text not in ("()", "[]", "{}"):
                return None
            o = stack.pop()
            pairs[o], pairs[k] = k, o
    return None if stack else pairs


def _enclosing(tokens: list[Token], pairs: dict[int, int], k: int) -> int | None:
    depth = 0
    for j in range(k - 1, -1, -1):
        t = tokens[j]
        if t.kind == "punct" and t.text in ")]}":
            depth += 1
        elif t.kind == "punct" and t.text in "([{":
            if depth == 0:
                return j
            depth -= 1
    return None


def _object_brace(tokens: list[Token], o: int) -> bool:
    before = tokens[o - 1] if o > 0 else None
    if before is None:
        return False
    if before.kind == "word":
        return before.text in ("return", "const", "let", "var", "case", "yield", "await", "typeof", "in", "of")
    if before.kind == "punct":
        return before.text in ("=", "(", ",", ":", "[", "?", "||", "&&", "??", "...", "+", "-", "!")
    return False


def _param_group(tokens: list[Token], pairs: dict[int, int], o: int) -> bool:
    close = pairs[o]
    after = tokens[close + 1] if close + 1 < len(tokens) else None
    before = tokens[o - 1] if o > 0 else None
    if after is not None and after.text == "=>":
        return True
    if before is not None and before.kind == "word":
        if before.text in ("function", "catch"):
            return True
        if before.text not in _BLOCK_KEYWORDS and after is not None and after.text == "{":
            two = tokens[o - 2] if o > 1 else None
            return two is not None and (two.text == "function" or two.text in ("{", "}", ";", ",", "static", "get", "set", "async"))
    return False


def _declared(tokens: list[Token], pairs: dict[int, int], k: int) -> bool:
    before = tokens[k - 1] if k > 0 else None
    after = tokens[k + 1] if k + 1 < len(tokens) else None
    if before is not None and before.kind == "word" and before.text in _DECLARERS:
        return True
    if after is not None and after.text == "=>" and (before is None or before.text != "."):
        return True
    o = _enclosing(tokens, pairs, k)
    return o is not None and tokens[o].text == "(" and _param_group(tokens, pairs, o)


def rename_declared(source: str, names: set[str]) -> str | None:
    tokens = tokenize(source)
    pairs = _matches(tokens) if tokens is not None else None
    if tokens is None or pairs is None:
        return None
    words = {t.text for t in tokens if t.kind == "word"}
    targets = {
        t.text for k, t in enumerate(tokens)
        if t.kind == "word" and t.text in names and t.text in FORBIDDEN and _declared(tokens, pairs, k)
    }
    if not targets:
        return None
    fresh: dict[str, str] = {}
    for name in sorted(targets):
        candidate, n = f"{name}Part", 2
        while candidate in words or candidate in fresh.values():
            candidate, n = f"{name}Part{n}", n + 1
        fresh[name] = candidate
    edits: list[tuple[int, int, str]] = []
    for k, t in enumerate(tokens):
        if t.kind != "word" or t.text not in fresh:
            continue
        before = tokens[k - 1] if k > 0 else None
        after = tokens[k + 1] if k + 1 < len(tokens) else None
        if before is not None and before.text in (".", "?."):
            continue
        o = _enclosing(tokens, pairs, k)
        in_object = o is not None and tokens[o].text == "{" and _object_brace(tokens, o)
        if in_object and before is not None and before.text in ("{", ",") and after is not None:
            if after.text == ":":
                continue
            if after.text in (",", "}"):
                edits.append((t.start, t.end, f"{t.text}: {fresh[t.text]}"))
                continue
        edits.append((t.start, t.end, fresh[t.text]))
    return _apply(source, edits) if edits else None


def _operand_start(tokens: list[Token], pairs: dict[int, int], k: int) -> int | None:
    while True:
        t = tokens[k]
        if t.kind == "punct" and t.text in (")", "]"):
            o = pairs[k]
            before = tokens[o - 1] if o > 0 else None
            callee = before is not None and (
                (before.kind in ("word", "num", "str") and before.text not in _BLOCK_KEYWORDS)
                or before.text in (")", "]")
            )
            if callee and before is not None and before.kind == "word" and before.text in _UNARY_WORDS:
                callee = False
            if not callee:
                return o
            k = o - 1
        elif t.kind in ("word", "num", "str"):
            if k >= 2 and tokens[k - 1].text in (".", "?."):
                k -= 2
                continue
            return k
        else:
            return None


def _operand_end(tokens: list[Token], pairs: dict[int, int], k: int) -> int | None:
    while k < len(tokens) and (tokens[k].text in ("-", "+", "!", "~") or tokens[k].text in _UNARY_WORDS):
        k += 1
    if k >= len(tokens):
        return None
    t = tokens[k]
    if t.kind == "punct" and t.text in ("(", "["):
        k = pairs[k]
    elif t.kind not in ("word", "num", "str"):
        return None
    while k + 1 < len(tokens):
        nxt = tokens[k + 1]
        if nxt.text in (".", "?.") and k + 2 < len(tokens) and tokens[k + 2].kind == "word":
            k += 2
        elif nxt.text in ("(", "["):
            k = pairs[k + 1]
        else:
            break
    if k + 1 < len(tokens) and tokens[k + 1].text == "**":
        return _operand_end(tokens, pairs, k + 2)
    return k


def wrap_unary_exponents(source: str) -> str | None:
    tokens = tokenize(source)
    pairs = _matches(tokens) if tokens is not None else None
    if tokens is None or pairs is None:
        return None
    edits: list[tuple[int, int, str]] = []
    for j, t in enumerate(tokens):
        if t.kind != "punct" or t.text != "**" or j == 0:
            continue
        start = _operand_start(tokens, pairs, j - 1)
        if start is None or start == 0:
            continue
        op = tokens[start - 1]
        unary = op.text in ("-", "+", "!", "~") or (op.kind == "word" and op.text in _UNARY_WORDS)
        if not unary or (op.text in ("-", "+") and _ends_expression(tokens[start - 2] if start >= 2 else None)):
            continue
        end = _operand_end(tokens, pairs, j + 1)
        if end is None:
            continue
        edits.append((tokens[start].start, tokens[start].start, "("))
        edits.append((tokens[end].end, tokens[end].end, ")"))
    return _apply(source, edits) if edits else None


def _apply(source: str, edits: list[tuple[int, int, str]]) -> str:
    out, last = [], 0
    for start, end, text in sorted(edits, key=lambda e: (e[0], e[1])):
        out.append(source[last:start])
        out.append(text)
        last = end
    out.append(source[last:])
    return "".join(out)


def failures(detail_json: str) -> list[dict]:
    try:
        data = json.loads(detail_json)
    except (TypeError, ValueError):
        return []
    found = data.get("failures") if isinstance(data, dict) else None
    return [f for f in found if isinstance(f, dict)] if isinstance(found, list) else []


def fix(source: str, detail_json: str) -> str | None:
    reported = failures(detail_json)
    names = {
        str(f.get("detail", "")).split(" at line", 1)[0].strip()
        for f in reported if f.get("rule") == "FORBIDDEN_IDENTIFIER"
    }
    exponent = any(f.get("rule") == "PARSE_ERROR" and EXPONENT_MESSAGE in str(f.get("detail", "")) for f in reported)
    fixed = source
    if names & FORBIDDEN:
        fixed = rename_declared(fixed, names & FORBIDDEN) or fixed
    if exponent:
        fixed = wrap_unary_exponents(fixed) or fixed
    return fixed if fixed != source else None

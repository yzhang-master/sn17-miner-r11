from __future__ import annotations

import re
from collections.abc import Callable

BLOCK = re.compile(
    r"^[ \t]*<{5,9}[ \t]*SEARCH[ \t]*\r?\n(.*?)^[ \t]*={5,9}[ \t]*\r?\n(.*?)^[ \t]*>{5,9}[ \t]*REPLACE[ \t]*$",
    re.MULTILINE | re.DOTALL,
)


class EditError(ValueError):
    pass


def parse(reply: str) -> list[tuple[str, str]]:
    return [(match.group(1), match.group(2)) for match in BLOCK.finditer(reply)]


def _lines(text: str) -> list[str]:
    text = text.replace("\r\n", "\n")
    return text[:-1].split("\n") if text.endswith("\n") else text.split("\n")


def _matches(lines: list[str], block: list[str], key: Callable[[str], str]) -> list[int]:
    target = [key(line) for line in block]
    keyed = [key(line) for line in lines]
    size = len(block)
    return [i for i in range(len(lines) - size + 1) if keyed[i : i + size] == target]


def apply(source: str, blocks: list[tuple[str, str]]) -> str:
    if not blocks:
        raise EditError("the reply contains no SEARCH/REPLACE blocks")
    lines = _lines(source)
    for number, (search, replace) in enumerate(blocks, 1):
        old = _lines(search)
        new = _lines(replace) if replace.strip() else []
        if not any(line.strip() for line in old):
            raise EditError(f"block {number}: empty SEARCH")
        hits: list[int] = []
        for key in (str.rstrip, str.strip):
            hits = _matches(lines, old, key)
            if hits:
                break
        if len(hits) != 1:
            raise EditError(f"block {number}: SEARCH matches {len(hits)} places")
        start = hits[0]
        lines[start : start + len(old)] = new
    return "\n".join(lines) + "\n"

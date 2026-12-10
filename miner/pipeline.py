from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from openai import APIConnectionError, APITimeoutError
from renderer_client import RenderRejected, RenderUnavailable
from witness_client import WitnessError

from . import codefix, edits, gate, prompts
from .allowlist import disallowed
from .budget import Budget, credits
from .calls import OutOfBudget, ask, estimate
from .views import FRONT, GRID, as_png, image_part, split_front
from .wrap import extract, fallback, wrap

SOL = "gpt-6.2-sol"
ASTRA = "gpt-6.2-astra"
DRAFT_EFFORT, DRAFT_MAX = "xhigh", 44000
REPAIR_EFFORT, REPAIR_MAX = "medium", 32768
MAX_OUTPUT = {("xhigh", "full"): 44000, ("high", "full"): 32768, ("xhigh", "edit"): 28000, ("high", "edit"): 16000}
STEPS: tuple[tuple[str, str, str, str], ...] = (
    (ASTRA, "xhigh", "shape", "full"), (ASTRA, "xhigh", "details", "full"), (SOL, "xhigh", "materials", "full"),
    (SOL, "xhigh", "finish", "full"), (SOL, "xhigh", "colour", "full"), (SOL, "xhigh", "", "full"),
    (SOL, "xhigh", "finish", "full"), (SOL, "xhigh", "", "full"),
    (SOL, "xhigh", "details", "full"), (SOL, "xhigh", "colour", "full"), (SOL, "xhigh", "", "full"), (SOL, "xhigh", "finish", "full"),
)
MIN_REWRITE_OUTPUT = 30000
TEXT_EFFORT, TEXT_MAX = "low", 3000
STEP_IMAGES = 6
GATE_IMAGES = 9


@dataclass
class Version:
    source: str
    wrapped: str
    front: bytes
    grid: bytes
    views: list[bytes]


@dataclass
class Trace:
    steps: list[dict[str, Any]] = field(default_factory=list)


def trace(event: dict[str, Any]) -> None:
    path = os.environ.get("SN17_MINER_TRACE")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, default=str) + "\n")


def save_version(prompt: str, label: str, version: Version | None, meta: dict[str, Any]) -> None:
    root = os.environ.get("SN17_MINER_VERSIONS")
    if not root or version is None:
        return
    directory = os.path.join(root, prompt)
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, f"{label}.js"), "w", encoding="utf-8") as handle:
        handle.write(version.wrapped)
    with open(os.path.join(directory, "index.jsonl"), "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"label": label, **meta}, default=str) + "\n")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


class Pipeline:
    def __init__(self, image: bytes, seed: int, witness: Any) -> None:
        self.seed = seed
        self.witness = witness
        self.prompt = hashlib.sha256(image).hexdigest()
        self.photo = image_part(as_png(image))
        self.budget = Budget()
        self.instructions = prompts.GENERATOR
        self.current: Version | None = None
        self.issues: list[str] = []
        self.trace = Trace()

    async def read_text(self) -> None:
        content = [self.photo, {"type": "input_text", "text": prompts.TEXT_USER}]
        replies = await asyncio.gather(*(
            ask(self.witness, self.budget, request_id=rid, model=SOL, effort=TEXT_EFFORT, instructions=prompts.TEXT_SYSTEM,
                content=content, max_output_tokens=TEXT_MAX, text=prompts.text_schema())
            for rid in (1, 2)))
        reads = []
        for reply in replies:
            try:
                reads.append(json.loads(reply.output_text)["items"] if reply is not None else None)
            except (ValueError, KeyError, TypeError, AttributeError):
                reads.append(None)
        if any(r is None for r in reads):
            return
        second = {_norm(item["text"]) for item in reads[1]}
        agreed = [item for item in reads[0] if _norm(item["text"]) in second and item["text"].strip()]
        if agreed:
            lines = "\n".join(f'- "{i["text"]}" on {i["where"]}, {i["colour"]}, {i["size"]}' for i in agreed[:12])
            self.instructions = prompts.GENERATOR + prompts.TEXT_NOTE.format(items=lines)

    async def reply(self, request_id: int, effort: str, max_output: int, content: list[dict[str, Any]],
                    model: str = SOL) -> str | None:
        reply = await ask(self.witness, self.budget, request_id=request_id, model=model, effort=effort,
                          instructions=self.instructions, content=content, max_output_tokens=max_output)
        return reply.output_text if reply is not None else None

    async def module(self, request_id: int, effort: str, max_output: int, content: list[dict[str, Any]],
                     model: str = SOL) -> str | None:
        text = await self.reply(request_id, effort, max_output, content, model)
        source = extract(text) if text is not None else None
        trace({"event": "module", "request_id": request_id, "model": model, "reply": text is not None, "extracted": source is not None,
               "chars": len(text or ""), "tail": text[-300:] if text is not None and source is None else None})
        return source

    async def edited(self, request_id: int, effort: str, content: list[dict[str, Any]], max_output: int | None = None) -> str | None:
        assert self.current is not None
        text = await self.reply(request_id, effort, max_output or MAX_OUTPUT[(effort, "edit")], content)
        if text is None:
            trace({"event": "edit", "request_id": request_id, "reply": False})
            return None
        blocks = edits.parse(text)
        try:
            source = edits.apply(self.current.source, blocks)
        except edits.EditError as error:
            source = extract(text) if not blocks else None
            trace({"event": "edit", "request_id": request_id, "blocks": len(blocks), "error": str(error),
                   "full_module": source is not None})
            return source
        trace({"event": "edit", "request_id": request_id, "blocks": len(blocks), "chars": len(text)})
        return source

    async def realize(self, source: str | None, request_id: int, repairs: int = 2, local: bool = True) -> Version | None:
        if source is None:
            return None
        bad = disallowed(source)
        try:
            if bad:
                raise ValueError("THREE names outside the allowed API: " + ", ".join(f"THREE.{b}" for b in bad))
            wrapped = wrap(source)
            front = await self.witness.render(wrapped, FRONT)
            grid = await self.witness.render(wrapped, GRID)
            return Version(source, wrapped, front, grid, split_front(front))
        except (ValueError, RenderRejected) as error:
            errors = error.detail_json if isinstance(error, RenderRejected) else str(error)
            trace({"event": "rejected", "request_id": request_id, "errors": errors[:1500], "repairs_left": repairs})
            if local and isinstance(error, RenderRejected):
                fixed_here = codefix.fix(source, error.detail_json)
                if fixed_here is not None:
                    trace({"event": "codefix", "request_id": request_id})
                    return await self.realize(fixed_here, request_id, repairs, local=False)
            if repairs <= 0:
                return None
            content = [{"type": "input_text", "text": prompts.REPAIR.format(errors=errors[:4000], source=source)}]
            fixed = await self.module(request_id, REPAIR_EFFORT, REPAIR_MAX, content)
            return await self.realize(fixed, request_id + 1, repairs - 1)

    async def draft(self) -> Version | None:
        for attempt in range(3):
            base = 10 + 10 * attempt
            content = [self.photo, {"type": "input_text", "text": prompts.DRAFT}]
            version = await self.realize(await self.module(base, DRAFT_EFFORT, DRAFT_MAX, content), base + 1)
            if version is not None:
                return version
        return None

    def step_costs(self, effort: str, mode: str, max_output: int | None = None, model: str = SOL) -> list[float]:
        assert self.current is not None
        text = (prompts.edit if mode == "edit" else prompts.rewrite)(self.current.source, "finish", self.issues)
        cap = MAX_OUTPUT[(effort, mode)] if max_output is None else max_output
        change = estimate(model, self.instructions, [{"type": "input_text", "text": text}]
                          + [{"type": "input_image"}] * STEP_IMAGES, cap)
        judge = estimate(gate.GATE_MODEL, prompts.GATE_SYSTEM, [{"type": "input_text", "text": prompts.gate_user()}]
                         + [{"type": "input_image"}] * GATE_IMAGES, gate.GATE_MAX_OUTPUT)
        return [change, judge, judge]

    def step_cap(self, effort: str, mode: str, model: str = SOL) -> int | None:
        full = MAX_OUTPUT[(effort, mode)]
        if self.budget.affords(self.step_costs(effort, mode, full, model)):
            return full
        change, judge, _ = self.step_costs(effort, mode, 0, model)
        per_token = credits(model, 0, 1)
        cap = int((self.budget.free() - change - 2 * judge) // per_token)
        if cap < min(MIN_REWRITE_OUTPUT, full) or not self.budget.affords(self.step_costs(effort, mode, cap, model)):
            return None
        return min(cap, full)

    async def step(self, index: int, effort: str, focus: str, mode: str, max_output: int | None = None,
                   model: str = SOL) -> None:
        assert self.current is not None
        base = 100 + 10 * index
        ask_text = (prompts.edit if mode == "edit" else prompts.rewrite)(self.current.source, focus, self.issues)
        content = [self.photo, *(image_part(v) for v in self.current.views), image_part(self.current.grid),
                   {"type": "input_text", "text": ask_text}]
        cap = MAX_OUTPUT[(effort, mode)] if max_output is None else max_output
        if mode == "edit":
            source = await self.edited(base, effort, content, cap)
        else:
            source = await self.module(base, effort, cap, content, model)
        child = await self.realize(source, base + 1)
        record: dict[str, Any] = {"step": index, "model": model, "effort": effort, "focus": focus, "mode": mode, "cap": cap,
                                  "child": child is not None}
        if child is not None:
            verdict = await gate.compare(self.witness, self.budget, self.photo, self.current.views, child.views, base + 3)
            record.update(keep=verdict.keep_new, old=verdict.mean_old, new=verdict.mean_new, views=verdict.views_used)
            if verdict.keep_new:
                self.current = child
                self.issues = verdict.issues_new
            else:
                self.issues = verdict.issues_old
        trace({"event": "step", **record, "spent": round(self.budget.spent), "calls": self.budget.calls})
        self.trace.steps.append(record)
        save_version(self.prompt, f"step{index:02d}_{mode}_{'kept' if record.get('keep') else 'dropped'}", child,
                     {**record, "spent": round(self.budget.spent), "calls": self.budget.calls})

    async def run(self) -> str:
        await self.read_text()
        self.current = await self.draft()
        if self.current is None:
            return fallback()
        save_version(self.prompt, "draft", self.current, {"spent": round(self.budget.spent), "calls": self.budget.calls})
        for index, (model, effort, focus, mode) in enumerate(STEPS):
            cap = self.step_cap(effort, mode, model)
            if cap is None:
                continue
            await self.step(index, effort, focus, mode, cap, model)
        save_version(self.prompt, "final", self.current, {"spent": round(self.budget.spent), "calls": self.budget.calls})
        return self.current.wrapped


async def run(image: bytes, seed: int, witness: Any) -> str | None:
    pipeline = Pipeline(image, seed, witness)
    try:
        return await pipeline.run()
    except (APIConnectionError, APITimeoutError, RenderUnavailable):
        raise
    except WitnessError:
        if pipeline.current is not None:
            return pipeline.current.wrapped
        raise
    except OutOfBudget:
        return pipeline.current.wrapped if pipeline.current else fallback()

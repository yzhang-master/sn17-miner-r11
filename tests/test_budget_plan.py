from miner import gate, prompts
from miner.budget import CALL_LIMIT, CREDIT_LIMIT, SAFETY, Budget
from miner.budget import credits
from miner.pipeline import ASTRA, MAX_OUTPUT, MIN_REWRITE_OUTPUT, SOL, STEPS, Pipeline, Version


def pipeline_with(spent: float, calls: int = 0, source_chars: int = 30000) -> Pipeline:
    p = object.__new__(Pipeline)
    p.current = Version("x" * source_chars, "", b"", b"", [])
    p.issues, p.instructions = [], prompts.GENERATOR
    p.budget = Budget(spent=spent, calls=calls)
    return p


def test_full_cap_while_the_whole_step_fits():
    assert pipeline_with(0).step_cap("xhigh", "full") == MAX_OUTPUT[("xhigh", "full")]


def test_cap_shrinks_late_but_never_below_the_floor():
    usable = CREDIT_LIMIT * (1 - SAFETY)
    full = sum(pipeline_with(0).step_costs("xhigh", "full"))
    lowest = sum(pipeline_with(0).step_costs("xhigh", "full", MIN_REWRITE_OUTPUT))
    mid = pipeline_with(usable - (full + lowest) / 2)
    cap = mid.step_cap("xhigh", "full")
    assert cap is not None and MIN_REWRITE_OUTPUT <= cap < MAX_OUTPUT[("xhigh", "full")]
    assert sum(mid.step_costs("xhigh", "full", cap)) <= mid.budget.free()
    assert pipeline_with(usable - lowest + 1000).step_cap("xhigh", "full") is None


def test_call_limit_still_applies():
    assert pipeline_with(0, calls=CALL_LIMIT - 2).step_cap("xhigh", "full") is None


def test_room_for_more_steps_than_s8():
    assert len(STEPS) == 12 and all(effort == "xhigh" and mode == "full" for _, effort, _, mode in STEPS)
    assert gate.GATE_MAX_OUTPUT == 3000 and SAFETY == 0.01
    s10 = sum(pipeline_with(0).step_costs("xhigh", "full", MIN_REWRITE_OUTPUT))
    assert s10 < 600_000


def test_s13_astra_steps_are_priced_at_astra_rates():
    assert [m for m, *_ in STEPS[:2]] == [ASTRA, ASTRA] and all(m == SOL for m, *_ in STEPS[2:])
    sol = pipeline_with(0).step_costs("xhigh", "full", None, SOL)[0]
    astra = pipeline_with(0).step_costs("xhigh", "full", None, ASTRA)[0]
    assert 3.9 < astra / sol < 4.1
    assert pipeline_with(150_000).step_cap("xhigh", "full", ASTRA) == MAX_OUTPUT[("xhigh", "full")]
    p = pipeline_with(950_000)
    cap = p.step_cap("xhigh", "full", ASTRA)
    assert cap is not None and sum(p.step_costs("xhigh", "full", cap, ASTRA)) <= p.budget.free()
    late = pipeline_with(CREDIT_LIMIT * (1 - SAFETY) - 700_000)
    assert late.step_cap("xhigh", "full", ASTRA) is None and late.step_cap("xhigh", "full", SOL) is not None
    assert credits(ASTRA, 1, 1) == 48

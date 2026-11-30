"""The STN solver: ranges, clashes, soft constraints, 0-if-allowed."""
from forensynth.timeline.solver import Z, TConstraint, feasible, fix_zero_if_allowed, solve


def reading(cid, var, offset, lo, hi):
    """var - offset in [lo, hi]: a clock reading (true = reading + offset)."""
    return TConstraint(cid, offset, var, lo, hi)


def test_ranges_from_readings():
    cons = [TConstraint("ref", Z, "o:A", 0, 0), reading("r1", "s:a", "o:A", 100, 102)]
    res = solve(cons)
    assert res.feasible and res.bounds["s:a"] == (100, 102)


def test_clash_and_minimal_set():
    cons = [TConstraint("ref", Z, "o:A", 0, 0),
            reading("r1", "s:a", "o:A", 100, 101),
            reading("r2", "s:b", "o:A", 200, 201),
            TConstraint("same", "s:b", "s:a", -5, 5),         # a and b the same moment
            TConstraint("noise", Z, "s:c", 0, 1000)]
    res = solve(cons)
    assert not res.feasible
    assert {c.cid for c in res.clash} == {"ref", "r1", "r2", "same"} or {c.cid for c in res.clash} == {"r1", "r2", "same"}
    assert "noise" not in {c.cid for c in res.clash}


def _double_exit(shared_recorder: bool, second_anchor: bool):
    """Exit seen at 320 s on camera A and at 350 s on camera B (readings)."""
    cons = [TConstraint("ref", Z, "o:A", 0, 0),
            reading("a_exit", "s:a", "o:A", 320, 320),
            reading("b_exit", "s:b", "o:A" if shared_recorder else "o:B", 350, 350),
            TConstraint("same_exit", "s:b", "s:a", -2, 2)]
    if not shared_recorder:
        cons.append(TConstraint("bound:B", Z, "o:B", -3600, 3600))
        if second_anchor:
            cons += [reading("a_x", "s:x", "o:A", 100, 100), reading("b_x", "s:y", "o:B", 130, 130),
                     TConstraint("same_x", "s:y", "s:x", -2, 2)]
    return cons


def test_double_exit_shared_recorder_is_contradiction():
    assert not solve(_double_exit(True, False)).feasible


def test_double_exit_separate_recorders_offset_range():
    res = solve(_double_exit(False, False))
    lo, hi = res.bounds["o:B"]
    assert res.feasible and -32 <= lo <= -28 and -32 <= hi <= -28   # B runs about 30 s ahead
    _, res2, fixed = fix_zero_if_allowed(_double_exit(False, False), ["o:A", "o:B"])
    assert fixed == {"o:A": True, "o:B": False}                     # 0 not possible for B


def test_soft_declared_offset_dropped_when_measured_disagrees():
    cons = _double_exit(False, False) + [TConstraint("declared:B", Z, "o:B", 0, 0, soft=True)]
    res = solve(cons)
    assert res.feasible and [c.cid for c in res.dropped_soft] == ["declared:B"]


def test_zero_if_allowed_fixes_unconstrained():
    cons = [TConstraint("ref", Z, "o:A", 0, 0), TConstraint("bound:C", Z, "o:C", -60, 60),
            reading("c", "s:c", "o:C", 50, 50)]
    _, res, fixed = fix_zero_if_allowed(cons, ["o:C"])
    assert fixed["o:C"] and res.bounds["s:c"] == (50, 50)


def test_feasible_helper():
    assert feasible([TConstraint("a", Z, "x", 0, 10)])
    assert not feasible([TConstraint("a", Z, "x", 5, 10), TConstraint("b", Z, "x", 20, 30)])

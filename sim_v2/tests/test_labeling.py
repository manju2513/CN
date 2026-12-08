"""Every label rule on hand-made toy event traces (cells: 0 = source, 1 = target, 2 = third)."""

import pandas as pd
import pytest

from hosim.labeling import label_attempts, label_rlfs
from hosim.logger import EventLog

T_STORE, T_PP, T_END = 1.0, 1.0, 100.0


def trace(*rows):
    log = EventLog()
    for t, event, kw in rows:
        log.add(t, 0, event, **kw)
    return log.to_frame()


def attempt(t, aid=0, s=0, tg=1):
    return (t, "ATTEMPT", dict(source=s, target=tg, attempt_id=aid, mechanism="a3"))


def success(t, aid=0, s=0, tg=1, interruption=0.05):
    return [(t, "HO_EXEC", dict(source=s, target=tg, attempt_id=aid)),
            (t + interruption, "HO_COMPLETE", dict(source=s, target=tg, attempt_id=aid))]


def labels(ev, t_end=T_END):
    return label_attempts(ev, T_STORE, T_PP, t_end).set_index("attempt_id").label.to_dict()


def test_success():
    ev = trace(attempt(1.0), *success(1.1))
    assert labels(ev) == {0: "SUCCESS"}


def test_unresolved_when_window_not_over():
    ev = trace(attempt(1.0), *success(1.1))
    assert labels(ev, t_end=1.5) == {0: "UNRESOLVED"}
    assert labels(trace(attempt(1.0)), t_end=1.5) == {0: "UNRESOLVED"}


def test_too_late_rlf_in_source_reest_other():
    ev = trace(attempt(1.0), (1.8, "RLF", dict(source=0, attempt_id=0, reest_cell=1)))
    assert labels(ev) == {0: "TOO_LATE"}


def test_rlf_source_reest_source():
    ev = trace(attempt(1.0), (1.8, "RLF", dict(source=0, attempt_id=0, reest_cell=0)))
    assert labels(ev) == {0: "RLF_SOURCE_REEST_SOURCE"}


@pytest.mark.parametrize("reest, expected", [(0, "TOO_EARLY"), (2, "WRONG_CELL"), (1, "FAILURE_REEST_TARGET")])
def test_hof(reest, expected):
    ev = trace(attempt(1.0), (1.1, "HO_EXEC", dict(source=0, target=1, attempt_id=0)),
               (1.15, "HOF", dict(source=0, target=1, attempt_id=0, reest_cell=reest)))
    out = label_attempts(ev, T_STORE, T_PP, T_END)
    assert out.label.tolist() == [expected] and bool(out.hof.iloc[0])


@pytest.mark.parametrize("reest, expected", [(0, "TOO_EARLY"), (2, "WRONG_CELL"), (1, "FAILURE_REEST_TARGET")])
def test_rlf_shortly_after_handover(reest, expected):
    ev = trace(attempt(1.0), *success(1.1), (1.9, "RLF", dict(source=1, attempt_id=-1, reest_cell=reest)))
    assert labels(ev) == {0: expected}


def test_rlf_after_t_store_is_success():
    ev = trace(attempt(1.0), *success(1.1), (2.5, "RLF", dict(source=1, attempt_id=-1, reest_cell=0)))
    assert labels(ev) == {0: "SUCCESS"}


def test_ping_pong():
    ev = trace(attempt(1.0), *success(1.1), attempt(1.5, aid=1, s=1, tg=0), *success(1.6, aid=1, s=1, tg=0))
    lab = labels(ev)
    assert lab[0] == "PING_PONG" and lab[1] == "SUCCESS"


def test_return_after_t_pp_is_not_ping_pong():
    ev = trace(attempt(1.0), *success(1.1), attempt(2.2, aid=1, s=1, tg=0), *success(2.3, aid=1, s=1, tg=0))
    assert labels(ev)[0] == "SUCCESS"


def test_handover_to_third_cell_is_not_ping_pong():
    ev = trace(attempt(1.0), *success(1.1), attempt(1.5, aid=1, s=1, tg=2), *success(1.6, aid=1, s=1, tg=2))
    assert labels(ev)[0] == "SUCCESS"


def test_failure_takes_precedence_over_ping_pong():
    # RLF in target within T_store, re-establishment in the source: TOO_EARLY, not PING_PONG
    ev = trace(attempt(1.0), *success(1.1), (1.5, "RLF", dict(source=1, attempt_id=-1, reest_cell=0)))
    assert labels(ev)[0] == "TOO_EARLY"


def test_prep_released():
    ev = trace(attempt(1.0), (1.5, "ATTEMPT_RELEASED", dict(source=0, attempt_id=0)))
    assert labels(ev) == {0: "PREP_RELEASED"}


def test_executed_candidate_is_target():
    # CHO attempt opened for candidate 1 but executed to candidate 2; RLF in 2 -> reest in 1 = wrong cell
    ev = trace(attempt(1.0, tg=1), *success(1.2, tg=2), (1.6, "RLF", dict(source=2, attempt_id=-1, reest_cell=1)))
    out = label_attempts(ev, T_STORE, T_PP, T_END)
    assert out.target.tolist() == [2] and out.label.tolist() == ["WRONG_CELL"]


def test_rlf_shortly_after_ho_not_double_counted_as_too_late():
    # attempt 1 pending in the new cell when the RLF hits 0.4 s after HO 0: only HO 0 is a failure
    ev = trace(attempt(1.0), *success(1.1), attempt(1.3, aid=1, s=1, tg=2),
               (1.55, "RLF", dict(source=1, attempt_id=1, reest_cell=0)))
    assert labels(ev) == {0: "TOO_EARLY", 1: "PREV_HO_FAILURE"}


def test_a3_not_satisfied_during_ttt_is_not_an_attempt():
    # bug #3 of the reference code: no ATTEMPT event -> nothing to label as too-early
    ev = trace((1.0, "REEST", dict(target=0)))
    assert label_attempts(ev, T_STORE, T_PP, T_END).empty


def test_rlf_table():
    ev = trace((0.5, "REEST", dict(target=0)),
               (2.0, "RLF", dict(source=0, attempt_id=-1, reest_cell=1)),       # no HO -> too late no HO
               (2.3, "REEST", dict(target=1)),
               (5.0, "RLF", dict(source=1, attempt_id=-1, reest_cell=1)),       # same cell
               (5.3, "REEST", dict(target=1)),
               attempt(6.0, aid=0, s=1, tg=2), *success(6.1, aid=0, s=1, tg=2),
               (6.5, "RLF", dict(source=2, attempt_id=-1, reest_cell=1)),       # post HO
               (6.8, "REEST", dict(target=1)),
               attempt(8.0, aid=1, s=1, tg=0),
               (8.5, "RLF", dict(source=1, attempt_id=1, reest_cell=0)))         # during attempt
    r = label_rlfs(ev, T_STORE)
    assert r.label.tolist() == ["TOO_LATE_NO_HO", "RLF_SAME_CELL", "POST_HO", "DURING_ATTEMPT"]
    assert r.attributed_attempt.tolist() == [-1, -1, 0, 1]

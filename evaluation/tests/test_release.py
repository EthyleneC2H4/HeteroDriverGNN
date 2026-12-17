import shutil
import pytest
from design import ROOT
from replay import check, read_runs, turnover


def test_fixed_assignment(tmp_path):
    assert len(check()) == 210
    shutil.copytree(ROOT / "splits_v1", tmp_path / "splits_v1")
    (tmp_path / "splits_v1/r1_f1.json").write_text("{}")
    with pytest.raises(ValueError, match="r1_f1"):
        check(tmp_path)


def test_reject_missing_and_switched_rows():
    tasks = check()
    with pytest.raises(ValueError, match="grid"):
        read_runs([], tasks)
    row = dict(tasks[0], profile="formal", part="test", split_hash="different")
    with pytest.raises(ValueError, match="identity"):
        read_runs([row], tasks)


def test_same_yield_can_hide_turnover():
    a = [(i, int(i % 2 == 0)) for i in range(20)]
    b = [(i, int(i % 2 == 0)) for i in range(2, 22)]
    assert turnover(a, b) == (18, 2, 1, 1, 0)
    with pytest.raises(ValueError):
        turnover(a, a[:19] + [a[0]])
    with pytest.raises(ValueError):
        turnover(a, a[:19] + [(19, 1)])


def test_seed_pairs():
    from replay import seed_pairs

    lists = {(1, 1, s, "gate"): [(i, i % 2) for i in range(s, s + 20)] for s in (1, 2, 72)}
    rows = seed_pairs(lists)
    assert sorted(x["replaced"] for x in rows) == [1, 20, 20]
    assert sorted(x["shared"] for x in rows) == [0, 0, 19]

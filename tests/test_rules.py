import numpy as np

from fabspc import check_rules, violation_mask


def fired(values, rule):
    return check_rules(values, 0.0, 1.0, rules=(rule,))[rule]


def test_rule1():
    assert list(fired([0, 0, 3.5, 0, -4], 1)) == [2, 4]


def test_rule2_nine_same_side():
    x = [0.5] * 9
    assert list(fired(x, 2)) == [8]
    assert fired([0.5] * 8, 2).size == 0


def test_rule3_six_trending():
    x = [0, 0.1, 0.2, 0.3, 0.4, 0.5]
    assert list(fired(x, 3)) == [5]
    assert fired(x[:5], 3).size == 0


def test_rule4_alternating():
    x = [(-1) ** i * 0.5 for i in range(14)]
    assert list(fired(x, 4)) == [13]
    assert fired(x[:13], 4).size == 0


def test_rule5_two_of_three():
    assert list(fired([2.5, 0, 2.5], 5)) == [2]
    assert fired([2.5, 0, -2.5], 5).size == 0


def test_rule6_four_of_five():
    assert 4 in fired([1.5, 1.5, 0, 1.5, 1.5], 6)


def test_rule7_stratification():
    assert list(fired([0.1] * 15, 7)) == [14]


def test_rule8_mixture():
    x = [1.5, -1.5] * 4
    assert list(fired(x, 8)) == [7]


def test_in_control_data_rarely_fires_rule1():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 10000)
    assert fired(x, 1).size / x.size < 0.005


def test_nan_is_ignored_and_mask():
    res = check_rules([np.nan, 5.0, 0.0], 0, 1, rules=(1,))
    assert list(res[1]) == [1]
    assert list(violation_mask(res, 3)) == [False, True, False]

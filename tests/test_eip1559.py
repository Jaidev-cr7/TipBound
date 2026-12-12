import pytest

from chainfee.features.eip1559 import max_base_fee_after, next_base_fee, next_base_fee_array

GL = 30_000_000
TARGET = GL // 2
BASE = 10_000_000_000  # 10 gwei


def test_at_target_unchanged():
    assert next_base_fee(BASE, TARGET, GL) == BASE


def test_below_target_decreases():
    # 25% below target -> -12.5% * 0.5 = -6.25%... check exact integer formula
    used = TARGET // 2
    expected = BASE - BASE * (TARGET - used) // TARGET // 8
    assert next_base_fee(BASE, used, GL) == expected < BASE


def test_above_target_increases():
    used = TARGET + TARGET // 2
    expected = BASE + BASE * (TARGET - TARGET // 2) // TARGET // 8
    assert next_base_fee(BASE, used, GL) == expected > BASE


def test_max_upward_movement_full_block():
    assert next_base_fee(BASE, GL, GL) == BASE + BASE // 8  # +12.5%


def test_max_decrease_empty_block():
    assert next_base_fee(BASE, 0, GL) == BASE - BASE // 8  # -12.5%


def test_min_increase_is_one_wei():
    # tiny base fee: proportional delta rounds to 0 but increase must be at least 1 wei
    assert next_base_fee(7, TARGET + 1, GL) == 8


def test_integer_rounding_floor():
    base, used = 1_000_000_007, TARGET + 12345
    assert next_base_fee(base, used, GL) == base + (base * 12345 // TARGET // 8)
    # decrease side floors the delta (so the result rounds up)
    assert next_base_fee(base, TARGET - 12345, GL) == base - (base * 12345 // TARGET // 8)


def test_no_int64_overflow():
    huge = 10**15  # 1e6 gwei, base*delta exceeds int64
    assert next_base_fee(huge, GL, GL) == huge + huge // 8


def test_array_handles_missing():
    out = next_base_fee_array([BASE, None], [TARGET, 1], [GL, GL])
    assert out[0] == BASE and out[1] is None


def test_odd_gas_limit_target_floor():
    gl = 30_000_001
    assert next_base_fee(BASE, gl // 2, gl) == BASE


def test_max_base_fee_after():
    assert max_base_fee_after(BASE, 1) == BASE
    assert max_base_fee_after(BASE, 3) == (BASE + BASE // 8) + (BASE + BASE // 8) // 8


def test_invalid_gas_limit():
    with pytest.raises(ValueError):
        next_base_fee(BASE, 0, 1)

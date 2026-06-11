"""
Unit tests for fees.py -- per-venue transaction-cost model.

Run:  python -m pytest test_fees.py -v
  or: python test_fees.py   (falls back to a tiny built-in runner)
"""

import math

import fees


# --------------------------------------------------------------------------
# Kalshi
# --------------------------------------------------------------------------

def test_kalshi_peak_at_50c_one_contract():
    # 0.07 * 1 * 0.5 * 0.5 = 0.0175 -> ceil to cent -> 0.02
    assert fees.kalshi_fee(0.50, 1) == 0.02


def test_kalshi_peak_at_50c_100_contracts():
    # 0.07 * 100 * 0.25 = 1.75 exactly -> 1.75 (already whole cents)
    assert math.isclose(fees.kalshi_fee(0.50, 100), 1.75, abs_tol=1e-9)


def test_kalshi_symmetric_in_price():
    # parabola is symmetric: fee(p) == fee(1-p)
    assert fees.kalshi_fee(0.20, 250) == fees.kalshi_fee(0.80, 250)


def test_kalshi_cheaper_at_extremes():
    assert fees.kalshi_fee(0.10, 1000) < fees.kalshi_fee(0.50, 1000)


def test_kalshi_maker_is_quarter_of_taker_pre_round():
    # maker uses 0.25x rate; on a big order rounding is negligible.
    taker = fees.kalshi_fee(0.50, 10000, role="taker")
    maker = fees.kalshi_fee(0.50, 10000, role="maker")
    assert math.isclose(maker, taker * 0.25, rel_tol=1e-3)


def test_kalshi_ceil_rounds_up():
    # 0.07 * 3 * 0.5 * 0.5 = 0.0525 -> ceil to 0.06
    assert fees.kalshi_fee(0.50, 3) == 0.06


def test_kalshi_zero_at_price_extremes():
    assert fees.kalshi_fee(0.0, 100) == 0.0
    assert fees.kalshi_fee(1.0, 100) == 0.0


# --------------------------------------------------------------------------
# Polymarket
# --------------------------------------------------------------------------

def test_polymarket_politics_taker_50c():
    # 0.04 * 100 * 0.5 * 0.5 = 1.0, + 0.01 gas = 1.01
    assert math.isclose(fees.polymarket_fee(0.50, 100), 1.01, abs_tol=1e-9)


def test_polymarket_no_gas_option():
    assert math.isclose(
        fees.polymarket_fee(0.50, 100, include_gas=False), 1.0, abs_tol=1e-9
    )


def test_polymarket_maker_is_free_plus_gas():
    # maker rate 0 -> only gas remains
    assert math.isclose(
        fees.polymarket_fee(0.50, 100, role="maker"),
        fees.POLYGON_GAS_USD, abs_tol=1e-9,
    )


def test_polymarket_category_rates():
    # crypto (0.07) costs more than politics (0.04) at same trade
    pol = fees.polymarket_fee(0.50, 100, category="politics", include_gas=False)
    cry = fees.polymarket_fee(0.50, 100, category="crypto", include_gas=False)
    assert cry > pol
    assert math.isclose(cry, 0.07 * 100 * 0.25, abs_tol=1e-9)


def test_polymarket_geopolitics_is_free_ex_gas():
    assert math.isclose(
        fees.polymarket_fee(0.50, 100, category="geopolitics", include_gas=False),
        0.0, abs_tol=1e-9,
    )


def test_polymarket_unknown_category_raises():
    try:
        fees.polymarket_fee(0.5, 10, category="nonsense")
    except ValueError:
        return
    raise AssertionError("expected ValueError for unknown category")


def test_polymarket_symmetric_in_price():
    a = fees.polymarket_fee(0.30, 100, include_gas=False)
    b = fees.polymarket_fee(0.70, 100, include_gas=False)
    assert math.isclose(a, b, abs_tol=1e-12)


# --------------------------------------------------------------------------
# PredictIt
# --------------------------------------------------------------------------

def test_predictit_entry_fee_is_zero():
    assert fees.predictit_entry_fee(0.40, 100) == 0.0
    assert fees.per_trade_cost("predictit", 0.40, 100) == 0.0


def test_predictit_profit_fee_10pct():
    assert math.isclose(fees.predictit_profit_fee(100.0), 10.0, abs_tol=1e-9)


def test_predictit_no_fee_on_loss():
    assert fees.predictit_profit_fee(-50.0) == 0.0
    assert fees.predictit_profit_fee(0.0) == 0.0


def test_predictit_withdrawal_fee_5pct():
    assert math.isclose(fees.predictit_withdrawal_fee(200.0), 10.0, abs_tol=1e-9)


def test_predictit_round_trip_profit_and_withdrawal():
    # buy 100 @ 0.40, win at $1 -> gross profit = 100*(1-0.40)=60 -> 10% = 6
    # withdraw proceeds = 100*1 = 100 -> 5% = 5 ; total = 11
    rt = fees.round_trip_cost("predictit", 0.40, 100)
    assert math.isclose(rt.profit_fee, 6.0, abs_tol=1e-9)
    assert math.isclose(rt.withdrawal_fee, 5.0, abs_tol=1e-9)
    assert math.isclose(rt.total, 11.0, abs_tol=1e-9)
    assert rt.entry_cost == 0.0 and rt.exit_cost == 0.0


# --------------------------------------------------------------------------
# Manifold
# --------------------------------------------------------------------------

def test_manifold_is_free():
    assert fees.manifold_fee(0.50, 100) == 0.0
    assert fees.per_trade_cost("manifold", 0.50, 100) == 0.0
    rt = fees.round_trip_cost("manifold", 0.50, 100)
    assert rt.total == 0.0


# --------------------------------------------------------------------------
# Dispatch / round-trip / validation
# --------------------------------------------------------------------------

def test_per_trade_cost_dispatch_case_insensitive():
    assert fees.per_trade_cost("KALSHI", 0.50, 100) == fees.kalshi_fee(0.50, 100)


def test_unknown_venue_raises():
    for fn_args in [("foobet", 0.5, 10)]:
        try:
            fees.per_trade_cost(*fn_args)
        except ValueError:
            continue
        raise AssertionError("expected ValueError for unknown venue")


def test_orderbook_round_trip_is_two_legs():
    # Kalshi round trip with explicit exit price = entry + exit fees
    rt = fees.round_trip_cost("kalshi", 0.50, 100, exit_price=0.60)
    entry = fees.kalshi_fee(0.50, 100)
    exit_ = fees.kalshi_fee(0.60, 100)
    assert math.isclose(rt.entry_cost, entry, abs_tol=1e-12)
    assert math.isclose(rt.exit_cost, exit_, abs_tol=1e-12)
    assert math.isclose(rt.total, entry + exit_, abs_tol=1e-12)


def test_roundtrip_default_exit_uses_entry_price():
    rt = fees.round_trip_cost("kalshi", 0.50, 100)  # exit_price None
    assert math.isclose(rt.entry_cost, rt.exit_cost, abs_tol=1e-12)


def test_invalid_price_raises():
    for bad in (-0.01, 1.01, 2.0):
        try:
            fees.per_trade_cost("kalshi", bad, 100)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for price {bad}")


def test_invalid_size_raises():
    try:
        fees.per_trade_cost("kalshi", 0.5, -10)
    except ValueError:
        return
    raise AssertionError("expected ValueError for negative size")


def test_invalid_role_raises():
    try:
        fees.kalshi_fee(0.5, 100, role="bogus")
    except ValueError:
        return
    raise AssertionError("expected ValueError for bad role")


# --------------------------------------------------------------------------
# Tiny fallback runner (so `python test_fees.py` works without pytest)
# --------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for fn in fns:
        try:
            fn()
            passed += 1
            print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)

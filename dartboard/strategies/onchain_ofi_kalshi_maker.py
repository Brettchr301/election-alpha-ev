"""
onchain_ofi_kalshi_maker -- MAKER (passive-fill) variant of onchain_ofi_kalshi.

Identical OFI signal on the REAL Kalshi fill tape, but models a passive fill that
pays NO taker fee (best-case upper bound for the signal) by routing to a zero-fee
fee model while keeping real-money $0/$1 settlement. See onchain_ofi_kalshi.py.
"""
from __future__ import annotations

from .onchain_ofi_kalshi import OnchainOFIKalshi


class OnchainOFIKalshiMaker(OnchainOFIKalshi):
    name = "onchain_ofi_kalshi_maker"
    description = ("OFI tilt on REAL Kalshi fills, MAKER variant: same signal, "
                   "passive fill, no taker fee (best-case upper bound).")
    pays_taker_fee = False

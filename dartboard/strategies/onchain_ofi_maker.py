"""
onchain_ofi_maker -- MAKER (passive-fill) variant of the on-chain OFI dart.

Identical signal/decision to onchain_ofi, but models a PASSIVE fill that pays no
taker fee (best-case upper bound for the signal). It routes to a zero-fee venue in
the fee model while keeping real-money $0/$1 settlement. See onchain_ofi.py for the
full methodology and the honesty/coverage caveats (2 race_keys, tape not in split,
placebo can't perturb this dart).
"""
from __future__ import annotations

from .onchain_ofi import OnchainOFI


class OnchainOFIMaker(OnchainOFI):
    name = "onchain_ofi_maker"
    description = ("On-chain order-flow-imbalance tilt, MAKER variant: same OFI "
                   "signal but passive fill, no taker fee (best-case upper bound).")
    pays_taker_fee = False

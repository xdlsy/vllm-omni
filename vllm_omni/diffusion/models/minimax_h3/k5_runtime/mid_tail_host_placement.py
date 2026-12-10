# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Host-backing candidates for the middle copy window."""

BLOCKS = range(24, 31)
RANKS = range(1, 8)
FIXED_26 = frozenset({2, 4, 5, 7})
MID_TAIL_PLACEMENTS = [(rank, block) for rank in RANKS for block in BLOCKS if block != 26 or rank not in FIXED_26]
B11_B12_PLACEMENTS = [(rank, block) for rank in RANKS for block in (11, 12)]
BUNDLE_PLACEMENTS = MID_TAIL_PLACEMENTS + B11_B12_PLACEMENTS
EXTRA_BLOCKS = (2, 10, 13, 14, 15, 19, 20, 23, 38)
EXTRA_INDEXES = frozenset(block - 1 for block in EXTRA_BLOCKS)
EXTRA_PLACEMENTS = [(rank, block) for rank in RANKS for block in EXTRA_BLOCKS]
LATE_SHARED_BLOCKS = (8, 17, 37, 43, 48)
LATE_SHARED_INDEXES = frozenset(block - 1 for block in LATE_SHARED_BLOCKS)
TRIAL_PLACEMENTS = BUNDLE_PLACEMENTS + EXTRA_PLACEMENTS


def expected_local(rank, extra_enabled):
    placements = TRIAL_PLACEMENTS if extra_enabled else BUNDLE_PLACEMENTS
    return sorted(block for owner, block in placements if owner == rank)

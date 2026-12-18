"""Rule-A (and as-scored) rescoring of item 133 M's PandaSet-64 rows at IoU 0.7 and IoU 0.5 BEV (experiments_md 20261003_05 §5
item 133, design fixed 2026-12-18 13:10 JST), exactly as item 47's (analysis/item47_rule_a.py, run unchanged with its row table
swapped for M's: the 16 rows O, P, L, C1 x seeds 666 / 667 x stats none / target of analysis/make_item133_configs.py, scored on
S'' val). Ground truth is the target's unthinned label set, the same for every row.

    python3 analysis/item133_rule_a.py --out /home/koyama/data/item133/M/rule_a.json [--stats none|target] [--dry]   # CPU job
"""
import os
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / 'analysis'))

import item47_rule_a as r47  # noqa: E402


def rows(stats=None):
    import make_item133_configs as m133
    return [dict(row=row, seed=seed, job=job, stats=st, pkl=str(m133.m_result_pkl(part, row, seed, job, epoch, st, cfg)))
            for part, row, seed, job, epoch, st, cfg, _ in m133.M_ROWS if part == 'P' and (stats is None or st == stats)]


if __name__ == '__main__':
    r47.rows = rows
    r47.main()

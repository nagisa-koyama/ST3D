"""Joint detection + segmentation training on ST3D's CenterPoint (experiments_md 20261211_01).

NEW files only: no pcdet file is edited. This package is the one place in pcseg that calls pcdet's loader, augmentor,
processor, detector and evaluation (memory/repo/pcseg_shared_branch_rules.md rule 4, the exception of 2026-12-11).
"""

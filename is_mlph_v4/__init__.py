"""IS-MLPH v4: post-hoc improvements of the frozen v3. See docs_v4/PLAN_v4.md.

v4 never changes v2 or v3 files. It imports their code and adds switches that are off by default, so that
v4 with every switch off is v3 trained again on the same features.
"""

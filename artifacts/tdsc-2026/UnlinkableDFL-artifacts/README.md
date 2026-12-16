# UnlinkableDFL research artifacts

This export contains three core platform source snapshots, offline statistical code and selected aggregate experiment data. The platform snapshots are pinned to the S1, S2 and T-E commits listed in MANIFEST.json. The complete run environments and experiment launch configurations are separate artifacts.

Run python3 verify.py to verify SHA-256 checksums, dataset headers and row counts. The verifier uses the Python standard library. The offline estimators in evaluation were tested with NumPy 2.4.4 and SciPy 1.17.1 on Python 3.12.

Data tables preserve the reported run scope and existing confidence intervals. The EX-1 table contains diagnostic counts by load, with n/a for unavailable diagnostics. The EX-3e table gives paired availability changes against clean runs, with round spacing defined by successive round-open events. EX-9 traffic counts application-level traffic and model-origin packets separately, with two-sided 95% Student t intervals across five test seed means. Remaining table scopes are listed in evaluation/README.md and MANIFEST.json.

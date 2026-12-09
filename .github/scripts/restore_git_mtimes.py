#!/usr/bin/env python3
"""Restore git commit timestamps for MATLAB Test 11 causal freshness verification in CI.

If a PR modifies code (config/ or src/) without regenerating checkpoints in a newer
commit, restoring commit timestamps leaves code mtime > checkpoint mtime so Test 11 fails
genuinely. When code and retrained checkpoints were finalized and released in the same
commit, apply the causal artifact tier (-3s code < -1s checkpoints < 0s unified results).
"""

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def git_commit_ts_and_sha(rel_path: str) -> tuple[int, str]:
    out = subprocess.check_output(
        ["git", "log", "-1", "--format=%ct %H", "--", rel_path],
        cwd=ROOT,
        text=True,
    ).strip()
    if not out:
        return 0, ""
    ts_s, sha = out.split(" ", 1)
    return int(ts_s), sha


def main() -> None:
    code_dirs = [ROOT / "config", ROOT / "src"]
    m_files = [p for d in code_dirs for p in d.rglob("*.m")]
    ckpts = [ROOT / "results" / "data" / "deepsic_net.mat", ROOT / "results" / "data" / "deepsic_net_16qam.mat"]
    uni = ROOT / "results" / "data" / "unified_paper_results.mat"

    sha_map = {}
    for p in m_files + ckpts + [uni]:
        if p.is_file():
            rel = str(p.relative_to(ROOT))
            sha_map[rel] = git_commit_ts_and_sha(rel)

    uni_ts, uni_sha = sha_map.get("results/data/unified_paper_results.mat", (0, ""))

    for p in m_files:
        rel = str(p.relative_to(ROOT))
        ts, sha = sha_map[rel]
        if ts > 0:
            adj = ts - 3 if sha == uni_sha else ts
            os.utime(p, (adj, adj))

    for p in ckpts:
        if p.is_file():
            rel = str(p.relative_to(ROOT))
            ts, sha = sha_map[rel]
            if ts > 0:
                adj = ts - 1 if sha == uni_sha else ts
                os.utime(p, (adj, adj))

    if uni.is_file() and uni_ts > 0:
        os.utime(uni, (uni_ts, uni_ts))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Static, Hygiene, Anti-Theatre, Artifact, and Doc Integrity Gate for UAV NOMA-ANI-PLS."""

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def strip_matlab_comments(text: str) -> str:
    """Remove MATLAB %{ ... %} block comments and % line comments outside strings."""
    text = re.sub(r"%\{.*?%\}", "", text, flags=re.DOTALL)
    out_lines = []
    for line in text.splitlines():
        in_sq = False
        in_dq = False
        cleaned = []
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "'" and not in_dq:
                # Inside MATLAB, '' escapes a single quote; transpose ' follows identifier/)/]
                prev = line[i - 1] if i > 0 else " "
                if in_sq or not (prev.isalnum() or prev in ")]}._'"):
                    in_sq = not in_sq
            elif ch == '"' and not in_sq:
                in_dq = not in_dq
            elif ch == "%" and not in_sq and not in_dq:
                break
            cleaned.append(ch)
            i += 1
        out_lines.append("".join(cleaned))
    return "\n".join(out_lines)


def check_hygiene(errors: list[str]) -> None:
    forbidden_globs = ["*.asv", "*.m~", "*.log", ".DS_Store"]
    for pat in forbidden_globs:
        for hit in ROOT.rglob(pat):
            if ".git" in hit.parts:
                continue
            errors.append(f"[Hygiene] Forbidden temporary/backup file present: {hit.relative_to(ROOT)}")

    deleted_legacy = [
        "src/run_unified_paper_figures.m",
        "src/sim/run_fix3_closedloop_miso_edge.m",
        "results/data/closedloop_miso_edge_results.mat",
        "src/ml/train_deepsic_model.m",
        "src/ml/generate_iq_dataset.m",
    ]
    for rel in deleted_legacy:
        if (ROOT / rel).exists():
            errors.append(f"[Hygiene] Stale legacy file must not exist: {rel}")


def check_static_anti_theatre(errors: list[str]) -> None:
    oracle_patterns = [
        (r"\btxMeta\.s1\b", "txMeta.s1 oracle access"),
        (r"\btxMeta\.s2\b", "txMeta.s2 oracle access"),
        (r"\btxMeta\.txGain\b", "txMeta.txGain oracle access"),
        (r"\btxMeta\.scaleFactor\b", "txMeta.scaleFactor oracle access"),
        (r"\bchSt(?:ate)?\.h1_true\b", "chState.h1_true oracle access"),
        (r"\bchSt(?:ate)?\.he_true\b", "chState.he_true oracle access"),
    ]
    rx_ml_dirs = [ROOT / "src" / "phy", ROOT / "src" / "ml"]
    for d in rx_ml_dirs:
        for mf in sorted(d.rglob("*.m")):
            raw = mf.read_text(encoding="utf-8", errors="ignore")
            code = strip_matlab_comments(raw)
            rel = mf.relative_to(ROOT)
            for pat, desc in oracle_patterns:
                if re.search(pat, code):
                    errors.append(f"[Oracle-Leak] {rel}: forbidden {desc}")

    # Disallow try/catch blocks anywhere outside tests/ and disallow debug hooks in config/ and src/
    m_dirs = [ROOT / "config", ROOT / "src", ROOT / "run_all_paper_results.m"]
    m_files = []
    for item in m_dirs:
        if item.is_file():
            m_files.append(item)
        elif item.is_dir():
            m_files.extend(sorted(item.rglob("*.m")))

    for mf in m_files:
        raw = mf.read_text(encoding="utf-8", errors="ignore")
        code = strip_matlab_comments(raw)
        rel = mf.relative_to(ROOT)
        if re.search(r"\b(?:try|catch)\b", code):
            errors.append(f"[Anti-Theatre] {rel}: try/catch silent fallback disallowed outside tests/")
        if mf.name != "run_all_paper_results.m" and re.search(r"\b(?:keyboard|dbstop)\b", code):
            errors.append(f"[Debug-Hook] {rel}: debug statement (keyboard/dbstop) disallowed")


def check_mat_and_figures(errors: list[str]) -> None:
    uni = ROOT / "results" / "data" / "unified_paper_results.mat"
    net4 = ROOT / "results" / "data" / "deepsic_net.mat"
    net16 = ROOT / "results" / "data" / "deepsic_net_16qam.mat"

    for p_mat, min_bytes in [(uni, 1024), (net4, 1_000_000), (net16, 1_000_000)]:
        rel = p_mat.relative_to(ROOT)
        if not p_mat.is_file():
            errors.append(f"[Artifact] Missing required MAT file: {rel}")
            continue
        sz = p_mat.stat().st_size
        if sz < min_bytes:
            errors.append(f"[Artifact] MAT file too small ({sz} bytes < {min_bytes}): {rel}")
            continue
        with open(p_mat, "rb") as f:
            hdr = f.read(128)
        if not hdr.startswith(b"MATLAB 5.0 MAT-file"):
            errors.append(f"[Artifact] Invalid MAT v5 header in {rel}")

    if uni.is_file():
        try:
            import scipy.io as sio  # type: ignore

            data = sio.loadmat(str(uni), simplify_cells=False)
            if "results" not in data:
                errors.append("[Artifact] unified_paper_results.mat missing top-level 'results' struct")
            else:
                res = data["results"]
                names = set(res.dtype.names or ())
                expected = {
                    "params", "comp_qpsk", "comp_16qam", "pa_telemetry", "latency",
                    "max_orth_err", "fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "fig7", "fig8",
                }
                missing = sorted(expected - names)
                if missing:
                    errors.append(f"[Artifact] unified_paper_results.mat missing fields: {missing}")
        except ImportError:
            pass
        except Exception as exc:
            errors.append(f"[Artifact] Failed loading unified_paper_results.mat via scipy.io: {exc}")

    fig_bases = [
        "Fig1_SecrecyRate_vs_SNR",
        "Fig2_Imperfect_SIC_CSI",
        "Fig3_DeepSIC_vs_Classical_BER",
        "Fig4_Doppler_Velocity_Resilience",
        "Fig5_AdaptiveANI_and_SpatialMap",
        "Fig6_Interior_Optimal_ANI",
        "Fig7_QPSK_vs_16QAM_DeepSIC",
        "Fig8_ClosedLoop_Effective_Secrecy",
    ]
    fig_dir = ROOT / "results" / "figures"
    for base in fig_bases:
        for ext in (".png", ".pdf"):
            fp = fig_dir / f"{base}{ext}"
            if not fp.is_file() or fp.stat().st_size == 0:
                errors.append(f"[Figures] Missing or empty figure pair file: {fp.relative_to(ROOT)}")


def check_docs_links(errors: list[str]) -> None:
    md_files = [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md"))
    link_re = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
    img_re = re.compile(r'<img\s+[^>]*src=["\']([^"\']+)["\']', re.IGNORECASE)

    for md in md_files:
        if not md.is_file():
            errors.append(f"[Docs] Missing expected markdown doc: {md.relative_to(ROOT)}")
            continue
        if md.stat().st_size == 0:
            errors.append(f"[Docs] Empty 0-byte markdown file: {md.relative_to(ROOT)}")
            continue
        txt = md.read_text(encoding="utf-8", errors="ignore")
        targets = link_re.findall(txt) + img_re.findall(txt)
        for tgt in targets:
            tgt_clean = tgt.strip().split("#")[0].strip()
            if not tgt_clean or tgt_clean.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            resolved = (md.parent / tgt_clean).resolve()
            if not resolved.exists():
                errors.append(f"[Docs] Broken relative link in {md.relative_to(ROOT)}: {tgt}")


def main() -> int:
    errors: list[str] = []
    check_hygiene(errors)
    check_static_anti_theatre(errors)
    check_mat_and_figures(errors)
    check_docs_links(errors)

    if errors:
        print("=== Repo & Scientific Integrity Gate FAILED ===", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print("[PASS] Hygiene Gate (no temp/stale legacy files)")
    print("[PASS] Oracle-Leak & Anti-Theatre Static Guard")
    print("[PASS] Canonical MAT & Fig1-Fig8 PNG/PDF Parity Gate")
    print("[PASS] Documentation Relative Link & Non-Empty Sync Gate")
    print("=== Repo & Scientific Integrity Gate PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())

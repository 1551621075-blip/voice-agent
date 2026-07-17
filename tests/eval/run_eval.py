"""Batch eval across all prepared cases.

Usage:
  python -m tests.eval.run_eval [--cases case_01_zh_sales,case_02_en_training]

Writes docs/eval/<date>-eval.md with the aggregated confusion matrices
and per-case failures.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

from app.orchestrator import analyze
from tests.eval.metrics import ConfusionMatrix


CASES_DIR = Path("tests/data/cases")


def _load_case(case_id: str):
    d = CASES_DIR / case_id
    audio = d / "audio.mp3"
    keywords = json.loads((d / "keywords.json").read_text("utf-8"))
    gt = json.loads((d / "ground_truth.json").read_text("utf-8"))["keywords"]
    return audio, keywords, gt


async def _run_case(case_id: str):
    audio, kws, gt = _load_case(case_id)
    if not audio.exists():
        return None
    report = await analyze(str(audio), "\n".join(kws))
    by_raw = {k.keyword.raw: k for k in report.per_keyword}
    cm_p = ConfusionMatrix()
    cm_s = ConfusionMatrix()
    failures = []
    for exp in gt:
        got = by_raw[exp["raw"]]
        cm_p.add(exp["precision_expected"], got.precision_hit)
        cm_s.add(exp["semantic_expected"], got.semantic_hit)
        if exp["precision_expected"] != got.precision_hit:
            failures.append(f"[P] {exp['raw']}: expected="
                            f"{exp['precision_expected']} got="
                            f"{got.precision_hit}")
        if exp["semantic_expected"] != got.semantic_hit:
            failures.append(f"[S] {exp['raw']}: expected="
                            f"{exp['semantic_expected']} got="
                            f"{got.semantic_hit} "
                            f"(conf={got.semantic_confidence:.2f})")
    return case_id, cm_p, cm_s, failures, report


async def _main(cases: list[str]) -> None:
    lines = [f"# Eval report {datetime.utcnow().date()}\n"]
    lines.append("| case | P.precision | P.recall | P.F1 | "
                 "S.precision | S.recall | S.F1 |")
    lines.append("|---|---|---|---|---|---|---|")
    fail_blocks = []
    for cid in cases:
        r = await _run_case(cid)
        if r is None:
            lines.append(f"| {cid} | *(audio missing)* | | | | | |")
            continue
        _, cm_p, cm_s, failures, _ = r
        lines.append(
            f"| {cid} | {cm_p.precision:.2f} | {cm_p.recall:.2f} | "
            f"{cm_p.f1:.2f} | {cm_s.precision:.2f} | {cm_s.recall:.2f} | "
            f"{cm_s.f1:.2f} |")
        if failures:
            fail_blocks.append(f"## {cid} failures\n\n" +
                               "\n".join(f"- {f}" for f in failures))

    if fail_blocks:
        lines.append("\n---\n")
        lines.extend(fail_blocks)

    out = Path("docs/eval") / f"{datetime.utcnow().date()}-eval.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="case_01_zh_sales,case_02_en_training")
    args = ap.parse_args()
    asyncio.run(_main([c.strip() for c in args.cases.split(",") if c.strip()]))


if __name__ == "__main__":
    main()

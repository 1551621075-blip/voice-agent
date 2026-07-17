"""Gradio UI layout and event bindings."""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import gradio as gr

from app.config import get_config
from app.models import AnalysisReport
from app.modules.exporter import export_report
from app.orchestrator import analyze
from app.ui.report_html import render_html


CSS = """
#scores .card { padding: 16px; border-radius: 12px;
                background: linear-gradient(135deg,#f7fafc,#eef2ff); }
"""


def _keywords_table(report: AnalysisReport):
    rows = []
    for i, k in enumerate(report.per_keyword, 1):
        ev = " / ".join(f"[{e.start_sec:.1f}s] {e.quote}"
                        for e in k.semantic_evidence) or ""
        rows.append([
            i, k.keyword.raw,
            "✅" if k.precision_hit else "❌",
            f"{'✅' if k.semantic_hit else '❌'} ({k.semantic_confidence:.2f})",
            ev,
        ])
    return rows


async def _run(audio_path: str, keywords_text: str,
               enable_recall: bool, edit_distance: int, batch_size: int,
               progress: gr.Progress = gr.Progress()):
    if not audio_path:
        raise gr.Error("请先上传音频 / please upload audio.")
    if not keywords_text.strip():
        raise gr.Error("请输入至少一个关键词 / provide at least one keyword.")
    progress(0.05, desc="starting")
    cfg = get_config()
    cfg.enable_recall = enable_recall
    cfg.max_edit_distance = int(edit_distance)
    cfg.batch_size = int(batch_size)

    progress(0.15, desc="ASR + analysis")
    report = await analyze(audio_path, keywords_text, cfg=cfg)
    progress(0.90, desc="rendering")

    tmpdir = Path(tempfile.mkdtemp(prefix="vka_"))
    paths = {
        "json": export_report(report, "json", str(tmpdir / "report.json")),
        "html": export_report(report, "html", str(tmpdir / "report.html")),
        "xlsx": export_report(report, "xlsx", str(tmpdir / "report.xlsx")),
        "md":   export_report(report, "md",   str(tmpdir / "report.md")),
    }
    progress(1.0)
    return (
        f"{report.precision_score:.2f}",
        f"{report.semantic_score:.2f}",
        _keywords_table(report),
        render_html(report),
        paths["json"], paths["html"], paths["xlsx"], paths["md"],
    )


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Voice Keyword Analyzer", css=CSS) as demo:
        gr.Markdown("# 🎙️ Voice Keyword Analyzer\n"
                    "上传音频（最长 30 分钟），输入关键词，"
                    "得到「精准触达」与「语义提及」双指标。")
        with gr.Row():
            audio = gr.Audio(type="filepath", label="音频 / Audio")
            keywords = gr.Textbox(
                label="关键词 / Keywords (每行一个或逗号分隔，≤100)",
                lines=8, placeholder="退款政策\n免费试用\nrefund policy")
        with gr.Accordion("⚙️ 高级选项 / Advanced", open=False):
            enable_recall = gr.Checkbox(value=True, label="启用 BM25 召回优化")
            edit_distance = gr.Slider(0, 3, value=1, step=1,
                                      label="精准触达编辑距离容错")
            batch_size = gr.Slider(5, 30, value=15, step=1,
                                   label="语义批大小")
        run_btn = gr.Button("🚀 开始分析 / Analyze", variant="primary")

        with gr.Row(elem_id="scores"):
            with gr.Column():
                gr.Markdown("**Precision Touch**")
                precision_score = gr.Textbox(interactive=False, label="score")
            with gr.Column():
                gr.Markdown("**Semantic Mention**")
                semantic_score = gr.Textbox(interactive=False, label="score")
        table = gr.Dataframe(
            headers=["#", "Keyword", "Precision", "Semantic (conf)", "Evidence"],
            interactive=False, wrap=True, label="Per-keyword")
        html_report = gr.HTML(label="HTML report")
        with gr.Row():
            f_json = gr.File(label="⬇️ JSON")
            f_html = gr.File(label="⬇️ HTML")
            f_xlsx = gr.File(label="⬇️ Excel")
            f_md   = gr.File(label="⬇️ Markdown")

        run_btn.click(
            fn=_run,
            inputs=[audio, keywords, enable_recall, edit_distance, batch_size],
            outputs=[precision_score, semantic_score, table, html_report,
                     f_json, f_html, f_xlsx, f_md],
        )
    return demo

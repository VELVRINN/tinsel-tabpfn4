"""Studio 1080p Walkthrough Video Renderer for Tinsel (Door 10 Agent).

Reuses Door 08's sample-exact float32 NumPy audio framing (1600 samples/frame @ 48kHz/30fps),
Playwright 1080p interactive Streamlit captures, dark-mode HTML/CSS cards + RGBA overlays,
0.5s ffmpeg xfade beat transitions, -26 dB sidechain-ducked ambient pad, and -14 LUFS R128 mastering.

Usage:
  /usr/local/bin/python3 src/render_walkthrough_video.py --voice ryan
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.video_script import BEATS_META, INTRO_SILENCE_S, SCRIPT_CHUNKS, ScriptChunk  # noqa: E402

EXPORT_DIR = ROOT / "exports"
TMP_DIR = EXPORT_DIR / "render_tmp"
APP_VIDEO_DIR = TMP_DIR / "app_videos"
SLIDE_PNG_DIR = TMP_DIR / "slides"
OVERLAY_PNG_DIR = TMP_DIR / "overlays"
BEAT_CLIP_DIR = TMP_DIR / "beats"
QA_FRAME_DIR = TMP_DIR / "qa_frames"

VENV_PYTHON = ROOT / ".venv" / "bin" / "python3"
W, H = 1920, 1080
FPS = 30
XFADE_S = 0.50


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, check=check, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        msg = exc.stderr[-1500:] if exc.stderr else str(exc)
        raise RuntimeError(f"Command failed ({exc.returncode}): {' '.join(cmd[:6])}...\n{msg}") from exc


def _ffprobe_duration(path: Path) -> float:
    res = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
    )
    return float(res.stdout.strip())


def _inject_cursor_js(page: Any) -> None:
    page.evaluate(
        """() => {
            if (document.getElementById('studio-cursor')) return;
            const c = document.createElement('div');
            c.id = 'studio-cursor';
            c.style.cssText = [
                'position:fixed', 'left:960px', 'top:540px',
                'width:22px', 'height:22px', 'border-radius:50%',
                'background:rgba(56,189,248,0.88)',
                'border:3px solid #ffffff',
                'box-shadow:0 0 18px rgba(56,189,248,0.9)',
                'transform:translate(-50%,-50%)',
                'pointer-events:none', 'z-index:999999',
                'transition:transform 0.12s ease-out'
            ].join(';');
            document.body.appendChild(c);
            document.addEventListener('mousemove', e => {
                c.style.left = e.clientX + 'px';
                c.style.top = e.clientY + 'px';
            });
            document.addEventListener('mousedown', () => { c.style.transform = 'translate(-50%,-50%) scale(0.75)'; });
            document.addEventListener('mouseup', () => { c.style.transform = 'translate(-50%,-50%) scale(1.0)'; });
        }"""
    )
    page.add_style_tag(content="[data-testid='stHeader']{visibility:hidden !important;height:2.2rem !important;}")


def _glide_and_click(page: Any, locator: Any, prev_xy: tuple[float, float], pause_s: float = 2.0) -> tuple[float, float]:
    box = locator.bounding_box()
    if not box:
        locator.click()
        time.sleep(pause_s)
        return prev_xy
    tx, ty = box["x"] + box["width"] / 2.0, box["y"] + box["height"] / 2.0
    x1, y1 = prev_xy
    steps = 16
    for i in range(1, steps + 1):
        t = i / steps
        t_ease = 3 * t * t - 2 * t * t * t
        page.mouse.move(x1 + (tx - x1) * t_ease, y1 + (ty - y1) * t_ease)
        time.sleep(0.022)
    locator.click()
    time.sleep(pause_s)
    return (tx, ty)


def _trim_reencode_app_video(raw_webm: Path, out_mp4: Path, skip_s: float) -> Path:
    _run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{skip_s:.2f}",
            "-i",
            str(raw_webm),
            "-vf",
            f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=#0B1220,fps={FPS}",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ]
    )
    return out_mp4


def record_interactive_app_clips() -> dict[str, Path]:
    """Drive .venv Streamlit app/tinsel_app.py in Playwright and record 1080p interactive UI clips."""
    APP_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    targets = {
        "tab1_workshop": APP_VIDEO_DIR / "tab1_workshop.mp4",
        "tab2_router_leakage": APP_VIDEO_DIR / "tab2_router_leakage.mp4",
        "tab3_tab4_mcp": APP_VIDEO_DIR / "tab3_tab4_mcp.mp4",
    }

    py_exec = str(VENV_PYTHON if VENV_PYTHON.exists() else sys.executable)
    port = _free_port()
    proc = subprocess.Popen(
        [
            py_exec,
            "-m",
            "streamlit",
            "run",
            str(ROOT / "app/tinsel_app.py"),
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        ready = False
        for _ in range(45):
            try:
                with urllib.request.urlopen(f"{url}/_stcore/health", timeout=1.5) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise RuntimeError("Streamlit health check timed out.")

        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            try:
                browser = pw.chromium.launch(channel="chrome", headless=True)
            except Exception:
                browser = pw.chromium.launch(headless=True)

            # 1) Tab 1: North Pole Workshop 4-Turn Hero Demo + Raw LLM Compare toggle
            if not (targets["tab1_workshop"].exists() and _ffprobe_duration(targets["tab1_workshop"]) > 20.0):
                raw_dir1 = APP_VIDEO_DIR / "raw_tab1"
                raw_dir1.mkdir(parents=True, exist_ok=True)
                ctx1 = browser.new_context(
                    viewport={"width": W, "height": H},
                    record_video_dir=str(raw_dir1),
                    record_video_size={"width": W, "height": H},
                )
                page1 = ctx1.new_page()
                page1.goto(url, wait_until="domcontentloaded", timeout=30_000)
                page1.wait_for_selector("[role='tab']", timeout=25_000)
                time.sleep(2.2)
                _inject_cursor_js(page1)
                xy = (960.0, 540.0)
                for label, wait_s in [
                    ("Lookup (SQL)", 5.5),
                    ("Ambiguous (Dual View)", 5.5),
                    ("Prediction + 1-Call Drivers", 6.2),
                    ("What-If Counterfactual Flip", 6.8),
                ]:
                    btn = page1.locator("button:visible", has_text=label).first
                    xy = _glide_and_click(page1, btn, xy, pause_s=wait_s)

                # Toggle "Compare Raw Unguarded LLM vs. Tinsel" cleanly on Right Pane
                tog = page1.locator("[data-testid='stCheckbox']:visible", has_text="Compare Raw Unguarded LLM").first
                xy = _glide_and_click(page1, tog, xy, pause_s=6.0)
                rec1 = Path(page1.video.path())
                ctx1.close()
                _trim_reencode_app_video(rec1, targets["tab1_workshop"], 2.2)
            print(f"  [APP CLIP] tab1_workshop -> {_ffprobe_duration(targets['tab1_workshop']):.2f}s", flush=True)

            # 2) Tab 2: 120Q Router Threshold Sliders + Silent Leakage Scorecard
            raw_dir2 = APP_VIDEO_DIR / "raw_tab2"
            raw_dir2.mkdir(parents=True, exist_ok=True)
            ctx2 = browser.new_context(
                viewport={"width": W, "height": H},
                record_video_dir=str(raw_dir2),
                record_video_size={"width": W, "height": H},
            )
            page2 = ctx2.new_page()
            page2.goto(url, wait_until="domcontentloaded", timeout=30_000)
            page2.wait_for_selector("[role='tab']", timeout=25_000)
            time.sleep(2.0)
            _inject_cursor_js(page2)
            tabs2 = page2.locator("[role='tab']")
            xy2 = _glide_and_click(page2, tabs2.nth(1), (960.0, 540.0), pause_s=2.4)
            s_box = page2.locator("[data-testid='stSlider']:visible").first
            s_thumb = s_box.locator("[data-testid='stSliderThumbValue']")
            s_inp = s_box.locator("input").first
            sb = s_thumb.bounding_box() or {"x": 520, "y": 290, "width": 20, "height": 20}
            tx, ty = sb["x"] + sb["width"] / 2.0, sb["y"] + sb["height"] / 2.0
            for i in range(1, 17):
                t = i / 16.0
                t_ease = 3 * t * t - 2 * t * t * t
                page2.mouse.move(xy2[0] + (tx - xy2[0]) * t_ease, xy2[1] + (ty - xy2[1]) * t_ease)
                time.sleep(0.022)
            s_inp.focus()
            for _ in range(3):
                page2.keyboard.press("ArrowLeft")
                time.sleep(0.15)
            sb_l = s_thumb.bounding_box() or sb
            page2.mouse.move(sb_l["x"] + sb_l["width"] / 2.0, sb_l["y"] + sb_l["height"] / 2.0)
            time.sleep(2.0)
            for _ in range(4):
                page2.keyboard.press("ArrowRight")
                time.sleep(0.15)
            sb_r = s_thumb.bounding_box() or sb_l
            page2.mouse.move(sb_r["x"] + sb_r["width"] / 2.0, sb_r["y"] + sb_r["height"] / 2.0)
            time.sleep(2.2)
            page2.mouse.wheel(0, 620)
            time.sleep(3.5)
            rec2 = Path(page2.video.path())
            ctx2.close()
            _trim_reencode_app_video(rec2, targets["tab2_router_leakage"], 2.2)
            print(f"  [APP CLIP] tab2_router_leakage -> {_ffprobe_duration(targets['tab2_router_leakage']):.2f}s", flush=True)

            # 3) Tab 3 & Tab 4: Grounding, Split-CQR & Dual-Layer MCP Inspector
            raw_dir3 = APP_VIDEO_DIR / "raw_tab34"
            raw_dir3.mkdir(parents=True, exist_ok=True)
            ctx3 = browser.new_context(
                viewport={"width": W, "height": H},
                record_video_dir=str(raw_dir3),
                record_video_size={"width": W, "height": H},
            )
            page3 = ctx3.new_page()
            page3.goto(url, wait_until="domcontentloaded", timeout=30_000)
            page3.wait_for_selector("[role='tab']", timeout=25_000)
            time.sleep(2.0)
            _inject_cursor_js(page3)
            tabs3 = page3.locator("[role='tab']")
            xy3 = _glide_and_click(page3, tabs3.nth(2), (960.0, 540.0), pause_s=2.6)
            page3.mouse.wheel(0, 340)
            time.sleep(2.4)
            page3.mouse.wheel(0, -340)
            time.sleep(0.6)
            _glide_and_click(page3, tabs3.nth(3), xy3, pause_s=3.5)
            page3.mouse.wheel(0, 420)
            time.sleep(2.8)
            rec3 = Path(page3.video.path())
            ctx3.close()
            _trim_reencode_app_video(rec3, targets["tab3_tab4_mcp"], 2.2)
            print(f"  [APP CLIP] tab3_tab4_mcp -> {_ffprobe_duration(targets['tab3_tab4_mcp']):.2f}s", flush=True)

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    return targets


def _card_html_shell(body_html: str) -> str:
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: {W}px; height: {H}px; overflow: hidden;
    background: radial-gradient(circle at 18% 22%, #132240 0%, #0B1220 60%, #070C17 100%);
    color: #F8FAFC;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Segoe UI", sans-serif;
    position: relative;
  }}
  .grid-bg {{
    position: absolute; inset: 0;
    background-image: linear-gradient(rgba(148,163,184,0.055) 1px, transparent 1px),
                      linear-gradient(90deg, rgba(148,163,184,0.055) 1px, transparent 1px);
    background-size: 96px 96px;
  }}
</style>
</head>
<body>
  <div class="grid-bg"></div>
  {body_html}
</body>
</html>"""


def render_html_slides_and_overlays(
    chunks: list[ScriptChunk],
) -> tuple[dict[str, Path], dict[str, Path]]:
    """Render 1080p dark-mode HTML/CSS slides, dark figure spotlight frames, and RGBA overlays."""
    SLIDE_PNG_DIR.mkdir(parents=True, exist_ok=True)
    OVERLAY_PNG_DIR.mkdir(parents=True, exist_ok=True)

    slides: dict[str, Path] = {}
    overlays: dict[str, Path] = {}

    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(channel="chrome", headless=True)
        except Exception:
            browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)

        # 1) Story Cards
        hook_html = _card_html_shell(
            """
            <div style="position:relative;z-index:2;padding:96px 108px;">
              <div style="display:inline-block;padding:10px 22px;border-radius:999px;background:rgba(56,189,248,0.14);border:1.5px solid rgba(56,189,248,0.48);color:#38BDF8;font-size:22px;font-weight:700;letter-spacing:1.2px;">
                ADVENT OF TABPFN-4 &nbsp;·&nbsp; DOOR 10 (BEST PREDICTIVE AGENT)
              </div>
              <h1 style="margin-top:26px;font-size:74px;line-height:1.08;font-weight:800;letter-spacing:-1.5px;">
                Meet <span style="color:#10B981;">Tinsel</span>:<br/>
                <span style="color:#38BDF8;">Teach an Agent When to SQL</span><br/>
                <span style="color:#F8FAFC;">— and When to Call TabPFN-4</span>
              </h1>
              <p style="margin-top:22px;font-size:28px;color:#CBD5E1;max-width:1460px;line-height:1.4;">
                Hybrid routing, 10-check pre-flight leakage defense, KV-cached uncertainty &amp; 1-call attribution, and grounded prose over Dual-Layer MCP.
              </p>
              <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:24px;margin-top:52px;">
                <div style="background:rgba(17,28,51,0.92);border:1.5px solid rgba(56,189,248,0.55);border-radius:20px;padding:28px;">
                  <div style="font-size:40px;font-weight:800;color:#38BDF8;">0.17 ms</div>
                  <div style="margin-top:10px;font-size:21px;color:#CBD5E1;line-height:1.35;">Hybrid median route · 0.975 F1 · 55% zero-LLM</div>
                </div>
                <div style="background:rgba(17,28,51,0.92);border:1.5px solid rgba(16,185,129,0.55);border-radius:20px;padding:28px;">
                  <div style="font-size:40px;font-weight:800;color:#10B981;">10 / 10</div>
                  <div style="margin-top:10px;font-size:21px;color:#CBD5E1;line-height:1.35;">Silent CSV leaks caught vs. 3/10 Raw Gemini</div>
                </div>
                <div style="background:rgba(17,28,51,0.92);border:1.5px solid rgba(16,185,129,0.55);border-radius:20px;padding:28px;">
                  <div style="font-size:40px;font-weight:800;color:#10B981;">40 / 40</div>
                  <div style="margin-top:10px;font-size:21px;color:#CBD5E1;line-height:1.35;">Faithful turns · 0 / 175 unsupported numbers</div>
                </div>
                <div style="background:rgba(17,28,51,0.92);border:1.5px solid rgba(245,158,11,0.55);border-radius:20px;padding:28px;">
                  <div style="font-size:40px;font-weight:800;color:#F59E0B;">-52.8 pp</div>
                  <div style="margin-top:10px;font-size:21px;color:#CBD5E1;line-height:1.35;">Live Workshop What-If flip (Yes -> No in 598 ms)</div>
                </div>
              </div>
            </div>
            """
        )
        page.set_content(hook_html)
        p_hook = SLIDE_PNG_DIR / "hook_card.png"
        page.screenshot(path=str(p_hook))
        slides["hook_card"] = p_hook

        leak_html = _card_html_shell(
            """
            <div style="position:relative;z-index:2;padding:96px 108px;">
              <div style="font-size:24px;font-weight:700;color:#F43F5E;letter-spacing:1.2px;">WHY UNGUARDED LLM DATA AGENTS FAIL</div>
              <h2 style="margin-top:14px;font-size:58px;font-weight:800;">Eyeballing CSVs Breaks Lookups, Hygiene &amp; Numbers</h2>
              <p style="margin-top:14px;font-size:27px;color:#94A3B8;">Measured head-to-head on our locked 120-query &amp; 40-turn benchmarks.</p>
              <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:26px;margin-top:50px;">
                <div style="background:rgba(244,63,94,0.10);border:2px solid #F43F5E;border-radius:22px;padding:32px;">
                  <div style="font-size:22px;color:#F43F5E;font-weight:800;">SQL AGGREGATION FAILURE</div>
                  <div style="margin-top:14px;font-size:50px;font-weight:900;">8.0% <span style="font-size:24px;color:#94A3B8;">(2/25)</span></div>
                  <div style="margin-top:14px;font-size:22px;color:#E2E8F0;line-height:1.45;">Raw Gemini guesses from 10 rows.<br/><b style="color:#10B981;">Tinsel DuckDB: 100.0% (25/25)</b></div>
                </div>
                <div style="background:rgba(244,63,94,0.10);border:2px solid #F43F5E;border-radius:22px;padding:32px;">
                  <div style="font-size:22px;color:#F43F5E;font-weight:800;">UNSUPPORTED NUMERIC PROSE</div>
                  <div style="margin-top:14px;font-size:50px;font-weight:900;">57.97%</div>
                  <div style="margin-top:14px;font-size:22px;color:#E2E8F0;line-height:1.45;">80 / 138 claims ungrounded.<br/><b style="color:#10B981;">Tinsel Guard: 0.0% (0 / 175)</b></div>
                </div>
                <div style="background:rgba(245,158,11,0.10);border:2px solid #F59E0B;border-radius:22px;padding:32px;">
                  <div style="font-size:22px;color:#F59E0B;font-weight:800;">SILENT CSV LEAKAGE MISSES</div>
                  <div style="margin-top:14px;font-size:50px;font-weight:900;">30.0% <span style="font-size:24px;color:#94A3B8;">(3/10)</span></div>
                  <div style="margin-top:14px;font-size:22px;color:#E2E8F0;line-height:1.45;">Misses timestamps, duplicates &amp; NMI.<br/><b style="color:#10B981;">Tinsel Firewall: 100.0% (10/10)</b></div>
                </div>
              </div>
            </div>
            """
        )
        page.set_content(leak_html)
        p_leak = SLIDE_PNG_DIR / "leakage_hook_card.png"
        page.screenshot(path=str(p_leak))
        slides["leakage_hook_card"] = p_leak

        outro_html = _card_html_shell(
            """
            <div style="position:relative;z-index:2;padding:108px 116px;">
              <div style="font-size:24px;font-weight:700;color:#10B981;letter-spacing:1.2px;">ZERO-KEY REPLAY MODE · 100% REPRODUCIBLE</div>
              <h2 style="margin-top:16px;font-size:62px;font-weight:800;">Verify Tests, Inspect Traces &amp; Launch the Copilot</h2>
              <div style="margin-top:44px;background:#020617;border:1.5px solid #243452;border-radius:20px;padding:34px 40px;font-family:'SF Mono',Menlo,monospace;font-size:28px;line-height:1.7;color:#E2E8F0;">
                <div><span style="color:#38BDF8;">$</span> make verify &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span style="color:#64748B;"># audit-secrets + 16/16 zero-warning tests + AppTest</span></div>
                <div><span style="color:#38BDF8;">$</span> make dashboard &nbsp;&nbsp;<span style="color:#64748B;"># 4-tab Split-Screen Copilot (Zero-Key Replay)</span></div>
                <div><span style="color:#38BDF8;">$</span> make mcp-stdio &nbsp;&nbsp;<span style="color:#64748B;"># 6 typed FastMCP TabPFN-4 tools + DuckDB</span></div>
              </div>
              <div style="margin-top:44px;display:flex;gap:34px;font-size:24px;color:#94A3B8;">
                <span>272,000 total TabPFN credits audited (23.2M remaining)</span>
                <span>·</span>
                <span>Prior Labs MCP v3.4.11 parity</span>
                <span>·</span>
                <span>Author: Nishant bhati</span>
              </div>
            </div>
            """
        )
        page.set_content(outro_html)
        p_outro = SLIDE_PNG_DIR / "outro_card.png"
        page.screenshot(path=str(p_outro))
        slides["outro_card"] = p_outro

        # 2) Dark-mode Figure Spotlight Cards (matching #0B1220 canvas cleanly)
        fig_names = sorted({c.visual_target for c in chunks if c.visual_kind == "figure"})
        for fig_rel in fig_names:
            fig_path = ROOT / fig_rel
            b64_str = base64.b64encode(fig_path.read_bytes()).decode("ascii")
            b64_uri = f"data:image/png;base64,{b64_str}"
            fig_html = f"""<!DOCTYPE html>
<html><body style="margin:0;width:{W}px;height:{H}px;background:#0B1220;display:flex;align-items:center;justify-content:center;">
  <div style="width:1760px;height:840px;margin-top:16px;background:#0B1220;border-radius:20px;box-shadow:0 24px 60px rgba(0,0,0,0.60);border:2px solid #243452;padding:16px;display:flex;align-items:center;justify-content:center;">
    <img src="{b64_uri}" style="max-width:100%;max-height:100%;object-fit:contain;"/>
  </div>
</body></html>"""
            page.set_content(fig_html, wait_until="load")
            page.evaluate("() => Promise.all(Array.from(document.images).map(i => i.decode().catch(() => {})))")
            out_slide = SLIDE_PNG_DIR / f"{fig_path.stem}.png"
            page.screenshot(path=str(out_slide))
            slides[fig_rel] = out_slide

        # 3) Transparent RGBA overlays per chunk (top chapter pills + KPI badge + bottom pill caption)
        page_ov = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
        for c in chunks:
            pills_html = []
            for b_idx, b_lbl in BEATS_META.items():
                active = b_idx == c.beat
                bg = "rgba(16,185,129,0.24)" if active else "rgba(15,23,42,0.74)"
                bd = "1.5px solid #10B981" if active else "1px solid rgba(148,163,184,0.24)"
                col = "#F8FAFC" if active else "#94A3B8"
                fw = "700" if active else "500"
                pills_html.append(
                    f'<span style="padding:5px 11px;border-radius:999px;background:{bg};border:{bd};color:{col};font-size:14px;font-weight:{fw};">{html.escape(b_lbl)}</span>'
                )
            ov_html = f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"/></head>
<body style="margin:0;width:{W}px;height:{H}px;background:transparent;font-family:-apple-system,BlinkMacSystemFont,'Inter',sans-serif;position:relative;">
  <div style="position:absolute;top:16px;left:32px;right:32px;display:flex;justify-content:space-between;align-items:center;">
    <div style="display:flex;gap:7px;background:rgba(2,6,23,0.82);padding:7px 11px;border-radius:999px;border:1px solid rgba(148,163,184,0.25);">
      {''.join(pills_html)}
    </div>
    <div style="padding:8px 16px;border-radius:999px;background:rgba(15,23,42,0.92);border:1.5px solid #38BDF8;color:#38BDF8;font-size:16px;font-weight:700;box-shadow:0 6px 20px rgba(0,0,0,0.45);">
      {html.escape(c.kpi_badge)}
    </div>
  </div>
  <div style="position:absolute;bottom:20px;left:0;right:0;display:flex;justify-content:center;">
    <div style="max-width:1460px;padding:12px 26px;border-radius:16px;background:rgba(2,6,23,0.88);border:1px solid rgba(148,163,184,0.34);color:#F8FAFC;font-size:23px;font-weight:600;line-height:1.32;text-align:center;box-shadow:0 8px 28px rgba(0,0,0,0.5);">
      {html.escape(c.caption)}
    </div>
  </div>
</body></html>"""
            page_ov.set_content(ov_html)
            ov_path = OVERLAY_PNG_DIR / f"{c.chunk_id}.png"
            page_ov.screenshot(path=str(ov_path), omit_background=True)
            overlays[c.chunk_id] = ov_path

        browser.close()
    return slides, overlays


def _resample_to_48k_stereo(src_wav: Path, dst_wav: Path, sr_out: int = 48000) -> float:
    _run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src_wav),
            "-ar",
            str(sr_out),
            "-ac",
            "2",
            "-c:a",
            "pcm_f32le",
            str(dst_wav),
        ]
    )
    return _ffprobe_duration(dst_wav)


def build_voice_track_and_timeline(voice_name: str) -> tuple[Path, list[dict[str, Any]], float]:
    """Assemble sample-exact, frame-locked 48kHz stereo float32 voice track targeting ~180-195s."""
    voice_dir = EXPORT_DIR / f"audio_{voice_name.lower()}"
    if not voice_dir.exists():
        raise FileNotFoundError(f"Missing voice folder: {voice_dir}")

    sr_out = 48000
    samples_per_frame = sr_out // FPS  # 1600 samples/frame at 48kHz / 30fps
    audio_tmp = TMP_DIR / "audio_48k"
    audio_tmp.mkdir(parents=True, exist_ok=True)

    # First measure raw speech durations to auto-pick pause_scale cleanly inside [0.65, 0.95]
    raw_durs: list[tuple[ScriptChunk, Path, np.ndarray]] = []
    speech_total = 0.0
    for c in SCRIPT_CHUNKS:
        raw_wav = voice_dir / f"{c.chunk_id}.wav"
        norm_wav = audio_tmp / f"{c.chunk_id}.wav"
        _resample_to_48k_stereo(raw_wav, norm_wav, sr_out=sr_out)
        arr, sr_check = sf.read(str(norm_wav), dtype="float32", always_2d=True)
        if sr_check != sr_out:
            raise RuntimeError(f"Expected {sr_out} Hz for {norm_wav}, got {sr_check}")
        raw_durs.append((c, norm_wav, arr))
        speech_total += len(arr) / float(sr_out)

    # Choose pause_scale aiming neatly around ~185s (~3:05)
    raw_pauses = INTRO_SILENCE_S + sum(c.pause_after_s for c in SCRIPT_CHUNKS)
    target_pause_total = max(8.0, min(14.5, 186.0 - speech_total))
    pause_scale = min(0.95, max(0.65, target_pause_total / max(raw_pauses, 1e-6)))

    intro_frames = max(1, int(round(INTRO_SILENCE_S * pause_scale * FPS)))
    intro_s = intro_frames / float(FPS)
    master_arrays: list[np.ndarray] = [np.zeros((intro_frames * samples_per_frame, 2), dtype=np.float32)]

    t_cursor = intro_s
    timeline: list[dict[str, Any]] = []
    for c, _, arr in raw_durs:
        dur_s = len(arr) / float(sr_out)
        target_pause = max(0.22, c.pause_after_s * pause_scale)
        slot_frames = max(2, int(round((dur_s + target_pause) * FPS)))
        while slot_frames * samples_per_frame < len(arr):
            slot_frames += 1
        slot_dur_s = slot_frames / float(FPS)
        pad_samples = slot_frames * samples_per_frame - len(arr)

        master_arrays.append(arr)
        if pad_samples > 0:
            master_arrays.append(np.zeros((pad_samples, 2), dtype=np.float32))

        timeline.append(
            {
                "chunk": c,
                "speech_start_s": t_cursor,
                "speech_dur_s": dur_s,
                "pause_after_s": pad_samples / float(sr_out),
                "slot_dur_s": slot_dur_s,
            }
        )
        t_cursor += slot_dur_s

    voice_full = TMP_DIR / "voice_master_raw.wav"
    full_audio = np.concatenate(master_arrays, axis=0)
    sf.write(str(voice_full), full_audio, sr_out, subtype="FLOAT")
    return voice_full, timeline, intro_s


def _render_beat_video(
    beat_idx: int,
    beat_items: list[dict[str, Any]],
    slides: dict[str, Path],
    overlays: dict[str, Path],
    app_clips: dict[str, Path],
    has_next_beat: bool,
    intro_s: float,
) -> tuple[Path, float]:
    BEAT_CLIP_DIR.mkdir(parents=True, exist_ok=True)
    lead_s = intro_s if beat_idx == 1 else 0.0
    speech_slot_total = lead_s + sum(it["slot_dur_s"] for it in beat_items)
    out_beat = BEAT_CLIP_DIR / f"beat_{beat_idx:02d}.mp4"

    subclips: list[Path] = []
    app_cursors: dict[str, float] = {}
    for k, it in enumerate(beat_items):
        c: ScriptChunk = it["chunk"]
        dur = it["slot_dur_s"] + (lead_s if k == 0 else 0.0) + (XFADE_S if (k == len(beat_items) - 1 and has_next_beat) else 0.0)
        sub_p = BEAT_CLIP_DIR / f"sub_{c.chunk_id}.mp4"
        if c.visual_kind == "app_clip":
            clip_src = app_clips[c.visual_target]
            src_dur = _ffprobe_duration(clip_src)
            cur_s = app_cursors.get(c.visual_target, 0.0)
            avail = max(0.0, src_dur - cur_s)
            if avail <= 0.15:
                in_args = ["-sseof", "-0.20", "-i", str(clip_src)]
                vf_base = f"tpad=stop_mode=clone:stop_duration={dur + 0.5:.3f},trim=duration={dur:.4f},setpts=PTS-STARTPTS,fps={FPS}"
            elif avail < dur:
                pad_s = dur - avail + 0.2
                in_args = ["-ss", f"{cur_s:.3f}", "-i", str(clip_src)]
                vf_base = f"tpad=stop_mode=clone:stop_duration={pad_s:.3f},trim=duration={dur:.4f},setpts=PTS-STARTPTS,fps={FPS}"
            else:
                in_args = ["-ss", f"{cur_s:.3f}", "-i", str(clip_src)]
                vf_base = f"trim=duration={dur:.4f},setpts=PTS-STARTPTS,fps={FPS}"
            app_cursors[c.visual_target] = cur_s + dur
            _run(
                [
                    "ffmpeg",
                    "-y",
                    *in_args,
                    "-i",
                    str(overlays[c.chunk_id]),
                    "-filter_complex",
                    f"[0:v]{vf_base}[b];[b][1:v]overlay=0:0,setsar=1[v]",
                    "-map",
                    "[v]",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "17",
                    "-r",
                    str(FPS),
                    "-video_track_timescale",
                    "30000",
                    "-pix_fmt",
                    "yuv420p",
                    str(sub_p),
                ]
            )
        else:
            slide_png = slides[c.visual_target]
            n_frames = max(2, int(round(dur * FPS)))
            zoom_expr = (
                f"zoompan=z='1+0.025*on/{n_frames}':"
                f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={n_frames}:s={W}x{H}:fps={FPS}"
            )
            _run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(slide_png),
                    "-i",
                    str(overlays[c.chunk_id]),
                    "-filter_complex",
                    f"[0:v]{zoom_expr}[z];[z][1:v]overlay=0:0,setsar=1[v]",
                    "-map",
                    "[v]",
                    "-t",
                    f"{dur:.4f}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "17",
                    "-r",
                    str(FPS),
                    "-video_track_timescale",
                    "30000",
                    "-pix_fmt",
                    "yuv420p",
                    str(sub_p),
                ]
            )
        subclips.append(sub_p)

    if len(subclips) == 1:
        shutil.copyfile(subclips[0], out_beat)
    else:
        c_inputs = []
        c_tags = []
        for idx, p in enumerate(subclips):
            c_inputs += ["-i", str(p)]
            c_tags.append(f"[{idx}:v]")
        _run(
            [
                "ffmpeg",
                "-y",
                *c_inputs,
                "-filter_complex",
                f"{''.join(c_tags)}concat=n={len(subclips)}:v=1:a=0,setsar=1[vout]",
                "-map",
                "[vout]",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "17",
                "-r",
                str(FPS),
                "-video_track_timescale",
                "30000",
                "-pix_fmt",
                "yuv420p",
                str(out_beat),
            ]
        )
    return out_beat, speech_slot_total


def _measure_ebur128(mp4_path: Path) -> dict[str, Any]:
    res = subprocess.run(
        ["ffmpeg", "-i", str(mp4_path), "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    txt = res.stderr
    info: dict[str, Any] = {}
    for line in txt.splitlines()[-25:]:
        s = line.strip()
        if s.startswith("I:"):
            info["integrated_lufs"] = s
        elif s.startswith("LRA:"):
            info["loudness_range"] = s
        elif s.startswith("Peak:"):
            info["true_peak"] = s
    return info


def assemble_video_and_master_audio(
    voice_name: str,
    slides: dict[str, Path],
    overlays: dict[str, Path],
    app_clips: dict[str, Path],
) -> tuple[Path, dict[str, Any]]:
    """Stitch all 8 beats with exact probe-aligned 0.5s xfade + ducked Cmaj9 pad + R128 loudnorm."""
    voice_raw, timeline, intro_s = build_voice_track_and_timeline(voice_name)
    total_voice_s = _ffprobe_duration(voice_raw)

    by_beat: dict[int, list[dict[str, Any]]] = {}
    for item in timeline:
        by_beat.setdefault(item["chunk"].beat, []).append(item)

    beat_ids = sorted(by_beat.keys())
    beat_files: list[tuple[Path, float, int]] = []
    chapter_cursor = 0.0
    chapters: list[dict[str, Any]] = []
    for idx, b in enumerate(beat_ids):
        has_next = idx < len(beat_ids) - 1
        bf, net_dur = _render_beat_video(b, by_beat[b], slides, overlays, app_clips, has_next, intro_s)
        actual_dur = _ffprobe_duration(bf)
        beat_files.append((bf, actual_dur, b))
        chapters.append({
            "beat": b,
            "title": BEATS_META[b],
            "start_s": round(chapter_cursor, 2),
            "timestamp": f"{int(chapter_cursor // 60):d}:{int(round(chapter_cursor) % 60):02d}",
            "dur_s": round(net_dur, 2),
        })
        chapter_cursor += net_dur
        print(f"  [BEAT {b:02d}] rendered target_net={net_dur:.2f}s actual_file={actual_dur:.2f}s", flush=True)

    video_joined = TMP_DIR / "video_xfaded.mp4"
    inputs: list[str] = []
    for bf, _, _ in beat_files:
        inputs += ["-i", str(bf)]

    filter_parts: list[str] = []
    prev_label = "[0:v]"
    stream_dur = beat_files[0][1]
    for idx in range(len(beat_files) - 1):
        offset = max(0.0, stream_dur - XFADE_S)
        stream_dur = offset + beat_files[idx + 1][1]
        out_label = f"[vx{idx}]" if idx < len(beat_files) - 2 else "[vout]"
        filter_parts.append(
            f"{prev_label}[{idx + 1}:v]xfade=transition=fade:duration={XFADE_S:.2f}:offset={offset:.4f}{out_label}"
        )
        prev_label = out_label

    _run(
        [
            "ffmpeg",
            "-y",
            *inputs,
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vout]",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-r",
            str(FPS),
            "-pix_fmt",
            "yuv420p",
            str(video_joined),
        ]
    )

    out_mp4 = EXPORT_DIR / "tinsel_agent_door10.mp4"
    pad_expr = (
        "0.28*sin(2*PI*130.81*t)+0.22*sin(2*PI*196.00*t)+0.18*sin(2*PI*246.94*t)+0.14*sin(2*PI*293.66*t)"
    )
    fade_out_st = max(0.5, total_voice_s - 2.5)
    audio_fc = (
        f"aevalsrc='{pad_expr}':s=48000:c=stereo:d={total_voice_s:.3f},"
        f"lowpass=f=320,volume=-26dB,afade=t=in:st=0:d=2.0,afade=t=out:st={fade_out_st:.2f}:d=2.5[pad];"
        "[0:a]asplit=2[v_main][v_sc];"
        "[pad][v_sc]sidechaincompress=threshold=0.015:ratio=4:attack=30:release=400[pad_ducked];"
        "[v_main][pad_ducked]amix=inputs=2:duration=first:weights=1.0 1.0:normalize=0,"
        "loudnorm=I=-14:TP=-1.5:LRA=11[aout]"
    )
    _run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(voice_raw),
            "-i",
            str(video_joined),
            "-filter_complex",
            audio_fc,
            "-map",
            "1:v",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
    )

    v_joined_dur = _ffprobe_duration(video_joined)
    final_dur = _ffprobe_duration(out_mp4)
    if abs(v_joined_dur - total_voice_s) > 0.15:
        raise RuntimeError(f"A/V sync drift exceeded 0.15s: voice={total_voice_s:.3f}s vs video={v_joined_dur:.3f}s")

    # Verify ffprobe stream specs + ebur128 + extract 5 QA frames
    probe_json = json.loads(
        _run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out_mp4)]).stdout
    )
    ebur = _measure_ebur128(out_mp4)
    QA_FRAME_DIR.mkdir(parents=True, exist_ok=True)
    qa_frames: list[str] = []
    for i, frac in enumerate([0.04, 0.18, 0.42, 0.68, 0.94], start=1):
        ts = max(0.5, final_dur * frac)
        fp = QA_FRAME_DIR / f"qa_frame_{i}.png"
        _run(["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(out_mp4), "-vframes", "1", str(fp)])
        qa_frames.append(str(fp))

    summary = {
        "voice": voice_name,
        "output_mp4": str(out_mp4.relative_to(ROOT)),
        "voice_raw_dur_s": round(total_voice_s, 3),
        "video_xfaded_dur_s": round(v_joined_dur, 3),
        "final_mp4_dur_s": round(final_dur, 3),
        "av_sync_delta_s": round(abs(v_joined_dur - total_voice_s), 4),
        "size_mb": round(out_mp4.stat().st_size / 1e6, 2),
        "streams": probe_json.get("streams", []),
        "ebur128": ebur,
        "chapters": chapters,
        "qa_frames": qa_frames,
    }
    return out_mp4, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 1080p studio walkthrough MP4 for Door 10.")
    parser.add_argument("--voice", default="ryan", help="Voice subfolder under exports/audio_<voice>/.")
    parser.add_argument("--dry-run", action="store_true", help="Render slides & overlays only.")
    args = parser.parse_args()

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Building HTML slides & RGBA overlays (voice={args.voice})...", flush=True)
    slides, overlays = render_html_slides_and_overlays(SCRIPT_CHUNKS)
    print(f"Rendered {len(slides)} base slides & {len(overlays)} chunk overlays.", flush=True)
    if args.dry_run:
        return

    print("Recording live interactive Streamlit tabs (Tab 1 Workshop, Tab 2 Router/Leakage, Tab 3+4 MCP)...", flush=True)
    app_clips = record_interactive_app_clips()
    print("Stitching beats with 0.5s xfade + R128 mastering...", flush=True)
    out_mp4, summary = assemble_video_and_master_audio(args.voice, slides, overlays, app_clips)
    sum_path = TMP_DIR / "render_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"DONE -> {out_mp4} ({summary['size_mb']:.2f} MB, duration={summary['final_mp4_dur_s']:.2f}s, sync_delta={summary['av_sync_delta_s']:.4f}s)", flush=True)
    print("EBUR128:", summary["ebur128"], flush=True)


if __name__ == "__main__":
    main()

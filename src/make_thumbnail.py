"""Render a studio-grade 1280x720 YouTube thumbnail for Door 10 (Tinsel Predictive Agent).

Matches Door 08's dark-slate aesthetic (#0B1220 -> #111C33) with emerald (#10B981),
cyan (#38BDF8), and coral-red (#F43F5E), keeping the bottom-right 160x60 YouTube
timestamp safe zone completely clear and file size strictly < 2 MB.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT_PNG = ROOT / "assets" / "thumbnail_door10.png"
OUT_JPG = ROOT / "exports" / "thumbnail_door10.jpg"

W, H = 1280, 720
MAX_PNG_BYTES = int(1.8 * 1024 * 1024)


def build_thumbnail_html() -> str:
    """Return high-contrast 1280x720 HTML/CSS/SVG markup optimized for mobile previews."""
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: {W}px;
    height: {H}px;
    overflow: hidden;
    position: relative;
    background:
      radial-gradient(circle at 20% 25%, rgba(16, 185, 129, 0.14) 0%, transparent 45%),
      radial-gradient(circle at 80% 70%, rgba(56, 189, 248, 0.13) 0%, transparent 48%),
      radial-gradient(circle at 58% 20%, #111C33 0%, #0B1220 72%, #070C17 100%);
    color: #F8FAFC;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Segoe UI", sans-serif;
  }}
  .grid-bg {{
    position: absolute;
    inset: 0;
    background-image:
      linear-gradient(rgba(148, 163, 184, 0.055) 1px, transparent 1px),
      linear-gradient(90deg, rgba(148, 163, 184, 0.055) 1px, transparent 1px);
    background-size: 64px 64px;
  }}
  .container {{
    position: relative;
    z-index: 2;
    width: 100%;
    height: 100%;
    padding: 44px 54px 52px 56px;
    display: grid;
    grid-template-columns: 54% 46%;
    gap: 26px;
    align-items: center;
  }}
  .left-col {{
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: flex-start;
    height: 100%;
  }}
  .top-pill {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    padding: 9px 20px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.15);
    border: 1.5px solid rgba(56, 189, 248, 0.50);
    color: #7DD3FC;
    font-size: 19px;
    font-weight: 800;
    letter-spacing: 1.4px;
    text-transform: uppercase;
  }}
  .headline {{
    margin-top: 22px;
    font-weight: 900;
    line-height: 0.94;
    letter-spacing: -4px;
  }}
  .headline-top {{
    display: block;
    font-size: 112px;
    color: #FFFFFF;
    text-shadow: 0 8px 30px rgba(0, 0, 0, 0.45);
  }}
  .headline-bottom {{
    display: block;
    font-size: 116px;
    margin-top: 6px;
    background: linear-gradient(95deg, #34D399 0%, #38BDF8 55%, #FBBF24 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 6px 24px rgba(16, 185, 129, 0.35));
  }}
  .switch-wrap {{
    margin-top: 32px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}
  .route-pill {{
    width: 472px;
    height: 78px;
    border-radius: 999px;
    background: linear-gradient(90deg, rgba(56, 189, 248, 0.25) 0%, rgba(15, 23, 42, 0.94) 50%, rgba(16, 185, 129, 0.28) 100%);
    border: 2.5px solid rgba(226, 232, 240, 0.28);
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.55), inset 0 0 22px rgba(56, 189, 248, 0.16);
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 26px;
  }}
  .pill-sql {{
    font-size: 29px;
    font-weight: 900;
    letter-spacing: 1.4px;
    color: #38BDF8;
    text-shadow: 0 0 18px rgba(56, 189, 248, 0.70);
  }}
  .pill-mid {{
    width: 96px;
    height: 54px;
    border-radius: 999px;
    background: linear-gradient(135deg, #F8FAFC 0%, #CBD5E1 100%);
    border: 2.5px solid #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 28px;
    font-weight: 900;
    color: #0F172A;
  }}
  .pill-tabpfn {{
    font-size: 27px;
    font-weight: 900;
    letter-spacing: 1.2px;
    color: #34D399;
    text-shadow: 0 0 18px rgba(16, 185, 129, 0.75);
  }}
  .sub-label {{
    font-size: 32px;
    font-weight: 800;
    letter-spacing: -0.4px;
    color: #E2E8F0;
    margin-left: 4px;
  }}
  /* RIGHT COLUMN PROOF CARD (bottom-right 160x60 clear) */
  .right-col {{
    height: 100%;
    display: flex;
    align-items: flex-start;
    justify-content: flex-end;
    padding-top: 4px;
  }}
  .proof-card {{
    width: 100%;
    height: 572px;
    background: rgba(15, 23, 42, 0.90);
    border: 2px solid rgba(148, 163, 184, 0.28);
    border-radius: 28px;
    padding: 24px 24px 22px 24px;
    box-shadow: 0 28px 64px rgba(0, 0, 0, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .badges-row {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
  }}
  .stat-badge {{
    border-radius: 20px;
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}
  .badge-on {{
    background: linear-gradient(180deg, rgba(16, 185, 129, 0.22) 0%, rgba(16, 185, 129, 0.06) 100%);
    border: 2px solid rgba(16, 185, 129, 0.78);
    box-shadow: 0 0 26px rgba(16, 185, 129, 0.16);
  }}
  .badge-off {{
    background: linear-gradient(180deg, rgba(244, 63, 94, 0.22) 0%, rgba(244, 63, 94, 0.06) 100%);
    border: 2px solid rgba(244, 63, 94, 0.78);
    box-shadow: 0 0 26px rgba(244, 63, 94, 0.16);
  }}
  .badge-tag {{
    font-size: 17px;
    font-weight: 900;
    letter-spacing: 0.9px;
    text-transform: uppercase;
  }}
  .badge-val {{
    font-size: 56px;
    font-weight: 900;
    line-height: 1.02;
    letter-spacing: -1.5px;
    color: #FFFFFF;
  }}
  .badge-cap {{
    font-size: 20px;
    font-weight: 700;
    color: #CBD5E1;
  }}
  .flip-panel {{
    margin-top: 16px;
    flex: 1;
    background: rgba(7, 12, 23, 0.78);
    border: 1.5px solid rgba(148, 163, 184, 0.20);
    border-radius: 20px;
    padding: 18px 20px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .flip-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .flip-title {{
    font-size: 19px;
    font-weight: 800;
    letter-spacing: 0.5px;
    color: #E2E8F0;
    text-transform: uppercase;
  }}
  .router-tag {{
    font-size: 17px;
    font-weight: 800;
    color: #38BDF8;
    background: rgba(56, 189, 248, 0.16);
    border: 1px solid rgba(56, 189, 248, 0.48);
    padding: 5px 12px;
    border-radius: 999px;
  }}
  .bar-row {{
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .bar-lbl {{
    display: flex;
    justify-content: space-between;
    font-size: 22px;
    font-weight: 800;
  }}
  .bar-track {{
    width: 100%;
    height: 34px;
    background: rgba(30, 41, 59, 0.85);
    border-radius: 10px;
    overflow: hidden;
    position: relative;
  }}
  .bar-fill-base {{
    width: 96%;
    height: 100%;
    background: linear-gradient(90deg, #F43F5E 0%, #FB7185 100%);
    border-radius: 10px;
  }}
  .bar-fill-wi {{
    width: 46.6%;
    height: 100%;
    background: linear-gradient(90deg, #10B981 0%, #34D399 100%);
    border-radius: 10px;
    box-shadow: 0 0 20px rgba(16, 185, 129, 0.55);
  }}
  .flip-pill {{
    align-self: center;
    padding: 8px 22px;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.18);
    border: 2px solid #34D399;
    color: #34D399;
    font-size: 23px;
    font-weight: 900;
    letter-spacing: 0.4px;
  }}
</style>
</head>
<body>
  <div class="grid-bg"></div>
  <div class="container">
    <div class="left-col">
      <div class="top-pill">ADVENT OF TABPFN-4 &middot; DOOR 10</div>
      <div class="headline">
        <span class="headline-top">STOP LLM</span>
        <span class="headline-bottom">GUESSING</span>
      </div>
      <div class="switch-wrap">
        <div class="route-pill">
          <span class="pill-sql">SQL</span>
          <div class="pill-mid">&rlarr;</div>
          <span class="pill-tabpfn">TABPFN-4</span>
        </div>
        <div class="sub-label">Meet Tinsel &middot; Predictive MCP Agent</div>
      </div>
    </div>

    <div class="right-col">
      <div class="proof-card">
        <div class="badges-row">
          <div class="stat-badge badge-on">
            <div class="badge-tag" style="color:#34D399;">TINSEL FIREWALL</div>
            <div class="badge-val">10/10</div>
            <div class="badge-cap">Silent Leaks Caught</div>
          </div>
          <div class="stat-badge badge-off">
            <div class="badge-tag" style="color:#FB7185;">RAW GEMINI</div>
            <div class="badge-val">3/10</div>
            <div class="badge-cap">Misses Traps</div>
          </div>
        </div>

        <div class="flip-panel">
          <div class="flip-head">
            <span class="flip-title">LIVE WHAT-IF FLIP</span>
            <span class="router-tag">0.17 ms Router</span>
          </div>

          <div class="bar-row">
            <div class="bar-lbl">
              <span style="color:#FCA5A5;">Lead Time 6d</span>
              <span style="color:#FB7185;">99.4% (Yes)</span>
            </div>
            <div class="bar-track"><div class="bar-fill-base"></div></div>
          </div>

          <div class="bar-row">
            <div class="bar-lbl">
              <span style="color:#6EE7B7;">What-If 2d</span>
              <span style="color:#34D399;">46.6% (No)</span>
            </div>
            <div class="bar-track"><div class="bar-fill-wi"></div></div>
          </div>

          <div class="flip-pill">&minus;52.8 pp Live Counterfactual</div>
        </div>
      </div>
    </div>
  </div>
</body>
</html>"""


def render_thumbnail() -> dict:
    """Render 1280x720 PNG via headless Chromium (plus <2MB JPG fallback if PNG > 1.8 MB)."""
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(channel="chrome", headless=True)
        except Exception:
            browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
        page.set_content(build_thumbnail_html(), wait_until="load")
        page.screenshot(path=str(OUT_PNG))
        browser.close()

    png_bytes = OUT_PNG.stat().st_size
    jpg_bytes = None
    if png_bytes > MAX_PNG_BYTES:
        OUT_JPG.parent.mkdir(parents=True, exist_ok=True)
        Image.open(OUT_PNG).convert("RGB").save(OUT_JPG, quality=95, optimize=True)
        jpg_bytes = OUT_JPG.stat().st_size

    with Image.open(OUT_PNG) as im:
        dims = im.size
    return {
        "png_path": str(OUT_PNG),
        "dimensions": dims,
        "png_bytes": png_bytes,
        "jpg_path": str(OUT_JPG) if jpg_bytes is not None else None,
        "jpg_bytes": jpg_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Door 10 1280x720 YouTube thumbnail.")
    parser.add_argument("--mobile-preview", type=str, default=None, help="Optional temporary 320x180 preview path.")
    args = parser.parse_args()

    info = render_thumbnail()
    print(
        f"Rendered {info['png_path']} ({info['dimensions'][0]}x{info['dimensions'][1]}, "
        f"{info['png_bytes'] / 1024:.1f} KB)",
        flush=True,
    )
    if info["jpg_path"]:
        print(f"PNG > 1.8 MB; wrote optimized JPG {info['jpg_path']} ({info['jpg_bytes'] / 1024:.1f} KB)", flush=True)

    if args.mobile_preview:
        prev_p = Path(args.mobile_preview)
        prev_p.parent.mkdir(parents=True, exist_ok=True)
        Image.open(OUT_PNG).resize((320, 180), Image.Resampling.LANCZOS).save(prev_p)
        print(f"Saved temporary 320x180 preview -> {prev_p}", flush=True)


if __name__ == "__main__":
    main()

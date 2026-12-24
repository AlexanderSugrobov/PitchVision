from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import streamlit as st

from pitchvision.log_config import configure_logging
from pitchvision.video import MODELS, process_video

configure_logging()
logger = logging.getLogger("pitchvision.app")

st.set_page_config(page_title="PitchVision · 93:20", layout="wide", initial_sidebar_state="expanded")
DEMO_PATH = Path("assets/demo.mp4")
PREVIEW_PATH = Path("assets/preview.jpg")

is_e7b = st.query_params.get("model") == "E7b"
variant = "E7b" if is_e7b else "E6"
session_key = "pv_results_e7b" if is_e7b else "pv_results_e6"
variant_sub = "E7b (player + referee filter)" if is_e7b else "E6 (player)"
sidebar_caption = (
    "Модели: E0 `weights/yolov8n.pt` и E7b `weights/e6.pt` + `weights/e7b_filter.pt` (класс 0, imgsz=640, CPU)."
    if is_e7b
    else "Модели: E0 `weights/yolov8n.pt` и E6 `weights/e6.pt` (класс 0, imgsz=640, CPU)."
)

st.markdown("""
<style>
:root{--bg:#11151B;--card:#181E27;--line:#273140;--mint:#2EE59D;--sky:#6CABDD;--gold:#F5C451;--txt:#EDF2F7;--mut:#94A3B8;}
.stApp{background:radial-gradient(circle at 12% 0%,#1A2330 0%,var(--bg) 52%);color:var(--txt);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;}
section[data-testid="stSidebar"]{background:#141921;border-right:1px solid var(--line);}
.pv-hero{display:flex;justify-content:space-between;align-items:center;padding:18px 22px;border-radius:14px;background:linear-gradient(135deg,#18202B,#141B24);border:1px solid var(--line);margin-bottom:18px;}
.pv-title{font-size:1.7rem;font-weight:800;letter-spacing:.02em;margin:0;color:var(--txt);}
.pv-title span{color:var(--mint);}
.pv-sub{color:var(--mut);font-size:.92rem;margin:4px 0 0;}
.pv-clock{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-weight:800;font-size:1.15rem;padding:8px 14px;border-radius:10px;background:rgba(108,171,221,.12);border:1px solid var(--sky);color:var(--gold);letter-spacing:.08em;}
.pv-card{background:var(--card);border:1px solid var(--line);border-top:3px solid var(--mint);border-radius:12px;padding:14px 16px;margin-bottom:10px;}
.pv-card.e0{border-top-color:var(--sky);}
.pv-tag{display:inline-block;font-size:.75rem;font-weight:700;padding:2px 8px;border-radius:6px;background:rgba(46,229,157,.14);color:var(--mint);margin-right:8px;}
.pv-card.e0 .pv-tag{background:rgba(108,171,221,.15);color:var(--sky);}
.pv-meta{color:var(--mut);font-size:.82rem;margin-top:4px;}
.pv-kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:10px 0 12px;}
.pv-kpi{background:#12171F;border:1px solid var(--line);border-radius:10px;padding:8px 10px;}
.pv-kpi b{display:block;font-size:1.12rem;color:var(--mint);font-family:ui-monospace,Consolas,monospace;}
.pv-kpi span{font-size:.76rem;color:var(--mut);}
.stButton>button[kind="primary"]{background:var(--mint);color:#0B1115;border:none;font-weight:700;border-radius:10px;}
.stButton>button[kind="primary"]:hover{background:#24C887;color:#0B1115;}
.stDownloadButton>button{background:#1C2430;color:var(--txt);border:1px solid var(--line);border-radius:10px;font-weight:600;}
.stDownloadButton>button:hover{border-color:var(--mint);color:var(--mint);}
</style>
""" + f"""
<div class="pv-hero">
  <div>
    <h1 class="pv-title">Pitch<span>Vision</span></h1>
    <p class="pv-sub">Сравнение детекции игроков на поле · E0 (COCO person) против {variant_sub} · CPU 640</p>
  </div>
  <div class="pv-clock">93:20</div>
</div>
""", unsafe_allow_html=True)

st.session_state.setdefault(session_key, None)

with st.sidebar:
    st.markdown("### Параметры анализа")
    source_mode = st.radio("Источник видео", ["Демо (assets/demo.mp4)", "Загрузить MP4"])
    uploaded = st.file_uploader("Файл MP4", type=["mp4"]) if source_mode == "Загрузить MP4" else None
    conf = st.slider("Порог уверенности (conf)", 0.05, 0.95, 0.25, 0.05)
    run_btn = st.button(f"Запустить сравнение E0 vs {variant}", type="primary", use_container_width=True)
    st.caption(sidebar_caption)

if run_btn:
    if source_mode == "Демо (assets/demo.mp4)" and not DEMO_PATH.is_file():
        st.error(f"Демо-файл не найден: {DEMO_PATH}. Переключитесь на загрузку MP4.")
    elif source_mode == "Загрузить MP4" and uploaded is None:
        st.warning("Сначала загрузите видеофайл в формате MP4.")
    else:
        status = st.empty()
        bar = st.progress(0.0)
        runs: dict[str, dict] = {}
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            if source_mode == "Демо (assets/demo.mp4)":
                in_path, stem, src_name = DEMO_PATH, DEMO_PATH.stem, DEMO_PATH.name
            else:
                src_name = Path(uploaded.name).name
                stem = Path(src_name).stem or "video"
                in_path = tmp_dir / "upload.mp4"
                in_path.write_bytes(uploaded.getvalue())
            for step, key in enumerate(("E0", variant)):
                cfg = MODELS[key]
                out_mp4 = tmp_dir / f"out_{key.lower()}.mp4"

                def _on_progress(done: int, total: int, cur_fps: float, _s: int = step, _k: str = key) -> None:
                    frac = min(done / total, 1.0) if total > 0 else 0.5
                    bar.progress(min((_s + frac) / 2.0, 1.0))
                    of = f"/{total}" if total > 0 else ""
                    status.info(f"Обработка {_k} · кадр {done}{of} · {cur_fps:.1f} FPS")

                try:
                    stats = process_video(
                        in_path, cfg["weights"], out_mp4, conf=conf, progress_cb=_on_progress,
                        referee_filter=(key == "E7b"),
                    )
                    runs[key] = {
                        "ok": True, "stats": stats,
                        "mp4_bytes": out_mp4.read_bytes(),
                        "json_bytes": Path(stats["output_json"]).read_bytes(),
                        "mp4_name": f"{stem}_{key.lower()}.mp4",
                        "json_name": f"{stem}_{key.lower()}.json",
                    }
                except Exception as exc:
                    logger.exception("Video processing failed model=%s", key)
                    runs[key] = {"ok": False, "error": str(exc)}
            bar.progress(1.0)
            ok_count = sum(1 for r in runs.values() if r["ok"])
            if ok_count == len(runs):
                status.success("Сравнение завершено. Видео и JSON готовы к просмотру и скачиванию.")
            elif ok_count > 0:
                status.warning(f"Завершено частично ({ok_count} из {len(runs)}). Проверьте ошибки ниже.")
            else:
                status.error("Обработка не удалась для обеих моделей. Проверьте ошибки ниже.")
        st.session_state[session_key] = {"source": src_name, "conf": conf, "runs": runs}

res = st.session_state.get(session_key)
if res:
    st.caption(f"Источник: **{res['source']}** · Порог уверенности: **{res['conf']:.2f}**")
    col_e0, col_e1 = st.columns(2, gap="large")
    for col, key in ((col_e0, "E0"), (col_e1, variant)):
        cfg, item = MODELS[key], res["runs"][key]
        with col:
            cls = "pv-card e0" if key == "E0" else "pv-card"
            weights_meta = f"{cfg['weights']} + weights/e7b_filter.pt" if key == "E7b" else cfg["weights"]
            st.markdown(
                f'<div class="{cls}"><span class="pv-tag">{key}</span><b>{cfg["title"]}</b>'
                f'<div class="pv-meta">Веса: {weights_meta}</div></div>',
                unsafe_allow_html=True,
            )
            if not item["ok"]:
                st.error(item["error"])
                continue
            s = item["stats"]
            st.markdown(
                f'<div class="pv-kpis">'
                f'<div class="pv-kpi"><b>{s["processing_fps"]} FPS</b><span>Скорость обработки</span></div>'
                f'<div class="pv-kpi"><b>{s["total_detections"]}</b><span>Всего детекций</span></div>'
                f'<div class="pv-kpi"><b>{s["avg_detections"]}</b><span>Среднее на кадр</span></div></div>',
                unsafe_allow_html=True,
            )
            st.video(item["mp4_bytes"])
            st.caption(f"Кадров: {s['frame_count']} · Размер: {s['width']}×{s['height']} · Видео FPS: {s['fps']} · Время: {s['elapsed_sec']} с")
            d1, d2 = st.columns(2)
            d1.download_button(f"Скачать MP4 ({key})", item["mp4_bytes"], item["mp4_name"], "video/mp4", key=f"mp4_{key}", use_container_width=True)
            d2.download_button(f"Скачать JSON ({key})", item["json_bytes"], item["json_name"], "application/json", key=f"json_{key}", use_container_width=True)
else:
    st.info(f"Выберите демо-видео или загрузите MP4 слева, настройте порог и нажмите «Запустить сравнение E0 vs {variant}».")
    if PREVIEW_PATH.is_file():
        st.image(str(PREVIEW_PATH), use_container_width=True)

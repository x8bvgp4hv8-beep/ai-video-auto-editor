"""Streamlit-интерфейс к AI Video Auto-Editor.

Запуск:
    streamlit run ui_app.py

Это тонкая обёртка над теми же модулями, что использует CLI:
app/transcriber, app/silence, app/editor, app/exporter, app/srt,
app/analyzer. Бизнес-логика тут не дублируется.

Streamlit-нюансы (для новичка):
    Скрипт перезапускается СНОВА И СНОВА на каждом действии (клик,
    слайдер, чекбокс). Чтобы данные пережили rerun, кладём их в
    `st.session_state`. Виджеты с ключом `key=` хранят своё значение
    сами — на это и опираемся.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import streamlit as st

APP_ROOT = Path(__file__).resolve().parent
ENV_FILE = APP_ROOT / ".env"

# .env (для ANTHROPIC_API_KEY / GEMINI_API_KEY) загружается автоматически.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from app.config import Config
from app.editor import (
    EditDecisionList,
    build_edl,
    build_keep_clips,
    merge_removals,
)
from app.animated_subs import PRESETS as ANIM_SUB_PRESETS, write_animated_subs
from app.clip_extractor import (
    REASON_LABELS_RU,
    Highlight,
    edl_for_highlight,
    extract_highlights_with_raw,
)
from app.exporter import export_edl, export_fcpxml
from app.longform_builder import (
    plan_longform_edit,
    render_longform,
    summarize_sources,
)
from app.reel_builder import (
    process_one_source,
    render_reel,
    select_clips_for_reel,
)
from app.renderer import QUALITY_PRESETS, burn_subtitles, render_video
from app.silence import detect_silences
from app.srt import export_edited_srt, export_source_srt
from app.transcriber import TranscriptionResult, transcribe
from app.utils import (
    FFmpegError,
    check_ffmpeg_available,
    extract_audio,
    get_media_duration,
)


# ---------------------------------------------------------------------------
# Настройка страницы
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI Video Auto-Editor",
    page_icon="🎬",
    layout="wide",
)
st.title("🎬 AI Video Auto-Editor")
st.caption(
    "Загрузи видео с говорящим человеком — получишь FCPXML с автоматически "
    "вырезанными паузами, словами-паразитами и (опционально) повторами от LLM."
)

mode = st.radio(
    "Режим",
    [
        "📹 Один видос → один рендер",
        "🎞 Несколько → один шортс (60 сек)",
        "📚 Несколько → длинный ролик (3-20 мин)",
    ],
    horizontal=True,
    label_visibility="collapsed",
    key="w_mode",
)
REEL_MODE = mode.startswith("🎞")
LONGFORM_MODE = mode.startswith("📚")


# ---------------------------------------------------------------------------
# Состояние сессии
# ---------------------------------------------------------------------------

_DEFAULTS = {
    "video_path": None,         # путь к загруженному файлу
    "uploaded_name": None,      # имя файла — чтобы засечь новую загрузку
    "work_dir": None,           # временная папка под эту сессию
    "transcript": None,         # TranscriptionResult
    "silences": None,           # list[SilenceInterval]
    "edl": None,                # EditDecisionList (текущий после правок)
    "auto_edl": None,           # EditDecisionList как авто-собран (baseline)
    "keep_decisions": {},       # ключ-реза → True (резать) / False (оставить)
    "processed": False,
    "highlights": None,         # List[Highlight] от LLM
    "highlights_raw": None,     # сырой ответ LLM (для debug expander)
    "highlights_searched": False,  # был ли уже клик "найти"
}
for k, v in _DEFAULTS.items():
    st.session_state.setdefault(k, v)


# ---------------------------------------------------------------------------
# Хелперы
# ---------------------------------------------------------------------------

def _new_workdir() -> Path:
    """Создать свежую временную папку под эту сессию."""
    return Path(tempfile.mkdtemp(prefix="aivideoedit_"))


def _decision_key(r) -> str:
    """Стабильный строковый ключ для каждого реза.

    Используется и в `keep_decisions`, и как `key=` чекбокса. ВАЖНО —
    только латиница, цифры и подчёркивания: Streamlit не любит ключи
    со спецсимволами.
    """
    return f"r_{int(round(r.start * 1000))}_{int(round(r.end * 1000))}"


def _build_cfg_from_widgets() -> Config:
    """Собрать `Config` из текущих значений сайдбар-виджетов."""
    cfg = Config()
    cfg.pause_threshold_sec = st.session_state.w_pause
    cfg.silence_threshold_db = st.session_state.w_silence_db
    cfg.cut_padding_sec = st.session_state.w_pad
    cfg.filler_snap_window_sec = st.session_state.w_snap
    cfg.whisper_model_size = st.session_state.w_model
    cfg.whisper_language = (
        None if st.session_state.w_lang == "auto" else st.session_state.w_lang
    )
    cfg.frame_rate = float(st.session_state.w_fps)
    cfg.use_llm = st.session_state.w_use_llm
    cfg.llm_provider = st.session_state.w_llm_provider
    return cfg


def _export_artifacts(
    edl: EditDecisionList,
    transcript: TranscriptionResult,
    video_path: Path,
    work_dir: Path,
    cfg: Config,
) -> None:
    """Записать FCPXML / EDL / JSON / SRT в work_dir."""
    stem = video_path.stem
    export_fcpxml(
        edl, work_dir / f"{stem}.fcpxml",
        sequence_width=cfg.sequence_width,
        sequence_height=cfg.sequence_height,
    )
    export_edl(edl, work_dir / f"{stem}.edl")
    (work_dir / f"{stem}.edl.json").write_text(edl.to_json(), encoding="utf-8")
    (work_dir / f"{stem}.transcript.json").write_text(
        transcript.to_json(), encoding="utf-8"
    )
    if cfg.write_srt:
        export_source_srt(
            transcript, work_dir / f"{stem}.source.srt",
            max_chars=cfg.srt_max_chars,
            max_duration=cfg.srt_max_duration,
        )
        export_edited_srt(
            transcript, edl.clips, work_dir / f"{stem}.srt",
            max_chars=cfg.srt_max_chars,
            max_duration=cfg.srt_max_duration,
        )


def _format_ts(t: float) -> str:
    """Красивый таймкод 'M:SS.SS'."""
    m = int(t // 60)
    s = t - m * 60
    return f"{m}:{s:05.2f}"


# ---- API-key helpers --------------------------------------------------------

def _save_env_var(name: str, value: str) -> None:
    """Записать KEY=VALUE в .env, заменив существующую строку с тем же KEY.

    Существующий .env читается построчно, строки с этим именем
    отфильтровываются, в конец дописывается новая строка. Чужие
    переменные не трогаем.
    """
    existing_lines: list[str] = []
    if ENV_FILE.exists():
        with ENV_FILE.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.lstrip()
                # пропускаем старую запись по этому имени, остальное оставляем
                if stripped.startswith(f"{name}="):
                    continue
                existing_lines.append(line.rstrip("\n"))

    # Уберём конечные пустые строки, добавим нашу запись и финальный \n.
    while existing_lines and not existing_lines[-1].strip():
        existing_lines.pop()

    existing_lines.append(f"{name}={value}")
    ENV_FILE.write_text("\n".join(existing_lines) + "\n", encoding="utf-8")


def _has_key(*names: str) -> bool:
    """True если хотя бы одна из этих env-переменных есть и не пустая."""
    return any(bool(os.environ.get(n, "").strip()) for n in names)


def _mask(value: str) -> str:
    """Замаскировать ключ для UI — показываем только начало и хвост."""
    if not value:
        return ""
    if len(value) <= 12:
        return "•" * len(value)
    return f"{value[:6]}…{value[-4:]}"


def _render_key_form(
    provider: str,
    env_name: str,
    link_url: str,
    placeholder: str,
    cost_note: str,
) -> None:
    """Виджет ввода/сохранения API-ключа.

    Кнопка-ссылка открывает страницу получения ключа в браузере,
    input принимает ключ, кнопка «Сохранить» пишет его в .env
    проекта и сразу же в os.environ — чтобы текущая сессия его увидела
    без перезапуска приложения.
    """
    st.caption(cost_note)
    st.link_button(
        f"🔗 Получить бесплатный ключ {provider.capitalize()}",
        link_url,
        use_container_width=True,
    )
    new_key = st.text_input(
        "Вставь ключ сюда",
        value="",
        type="password",
        key=f"w_key_input_{provider}",
        placeholder=placeholder,
        label_visibility="collapsed",
    )
    save_btn = st.button(
        "💾 Сохранить ключ",
        key=f"btn_save_key_{provider}",
        disabled=not new_key.strip(),
        use_container_width=True,
    )
    if save_btn and new_key.strip():
        try:
            _save_env_var(env_name, new_key.strip())
            # Сразу применяем в текущей сессии — не дожидаясь перезапуска.
            os.environ[env_name] = new_key.strip()
            st.session_state["_key_saved_msg"] = (
                f"Ключ {provider.capitalize()} сохранён в .env"
            )
            st.rerun()
        except Exception as e:
            st.error(f"Не удалось сохранить: {e}")


# Тост о сохранении ключа — показываем один раз после rerun'а.
if st.session_state.get("_key_saved_msg"):
    st.toast(st.session_state.pop("_key_saved_msg"), icon="🔑")


# Перевод служебных причин-резов на русский для UI.
_REASON_LABELS = {
    "pause": "пауза",
    "head": "тишина в начале",
    "tail": "тишина в конце",
    "llm:repetition": "повтор",
    "llm:restart": "перезапуск фразы",
    "llm:self_correction": "самокоррекция",
    "llm:weak_take": "слабый дубль",
    "llm:filler_phrase": "фраза-паразит",
    "llm:off_topic": "отступление от темы",
}


def _ru_reason(reason: str) -> str:
    """Превратить технический reason в человекочитаемый ярлык на русском."""
    parts = reason.split("+")
    ru_parts = []
    for p in parts:
        if p in _REASON_LABELS:
            ru_parts.append(_REASON_LABELS[p])
        elif p.startswith("filler:"):
            word = p.split(":", 1)[1]
            ru_parts.append(f"слово-паразит «{word}»")
        elif p == "snap":
            ru_parts.append("подгонка к тишине")
        else:
            ru_parts.append(p)
    return " + ".join(ru_parts)


# ---------------------------------------------------------------------------
# Сайдбар — настройки
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Настройки")

    st.subheader("Резка")
    st.slider(
        "Порог паузы (сек)", 0.2, 2.0, 0.5, 0.05,
        key="w_pause",
        help="Тишины длиннее этого значения режутся.",
    )
    st.slider(
        "Порог тишины (дБ)", -60, -20, -35, 1,
        key="w_silence_db",
        help="Что тише — то тишина. Меньше = чувствительнее.",
    )
    st.slider(
        "Запас по краям (сек)", 0.0, 0.30, 0.08, 0.01,
        key="w_pad",
        help="Защитный буфер по обеим сторонам каждого реза.",
    )
    st.slider(
        "Окно snap'а филлеров (сек)", 0.0, 0.50, 0.25, 0.05,
        key="w_snap",
        help="Расширять резку слов-паразитов до ближайшей тишины в пределах этого окна.",
    )

    st.divider()
    st.subheader("Распознавание речи")
    st.selectbox(
        "Модель Whisper",
        ["tiny", "base", "small", "medium", "large-v3"],
        index=2,
        key="w_model",
        help="Больше = точнее, но медленнее. `small` — золотая середина на Mac.",
    )
    st.selectbox(
        "Язык",
        ["auto", "ru", "en"],
        index=0,
        key="w_lang",
        help="`auto` — Whisper определит сам.",
    )

    st.divider()
    st.subheader("LLM-анализ (опционально)")
    st.checkbox(
        "Искать повторы / перезапуски / слабые дубли",
        value=False,
        key="w_use_llm",
        help="Отправляет куски транскрипта в LLM. Нужен API-ключ — "
             "вводится тут же ниже.",
    )
    st.selectbox(
        "Провайдер",
        ["gemini", "claude"],
        index=0,
        key="w_llm_provider",
        help="Gemini — бесплатный тариф. Claude — платный.",
        disabled=not st.session_state.w_use_llm,
    )

    # ---- API-ключ -------------------------------------------------------
    if st.session_state.w_use_llm:
        provider = st.session_state.w_llm_provider

        if provider == "gemini":
            env_names = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
            link_url = "https://aistudio.google.com/app/apikey"
            display_name = "Gemini"
            placeholder = "AIzaSy..."
            cost_note = "🆓 Бесплатный тариф, карта не нужна."
        else:  # claude
            env_names = ("ANTHROPIC_API_KEY",)
            link_url = "https://console.anthropic.com/"
            display_name = "Claude"
            placeholder = "sk-ant-api03-..."
            cost_note = "💳 Платный — нужно пополнить от $5."

        existing_key = next(
            (os.environ.get(n, "").strip() for n in env_names
             if os.environ.get(n, "").strip()),
            "",
        )

        st.markdown("**Ключ API**")

        if existing_key:
            # Ключ уже есть — показываем замаскированно + кнопку «Сменить».
            st.success(f"✓ {display_name}: `{_mask(existing_key)}`")
            with st.expander("Сменить ключ"):
                _render_key_form(provider, env_names[0], link_url, placeholder, cost_note)
        else:
            # Ключа нет — большой блок с инструкцией и формой.
            st.warning(f"Для LLM-анализа нужен ключ {display_name}.")
            _render_key_form(provider, env_names[0], link_url, placeholder, cost_note)

    st.divider()
    st.subheader("Вывод")
    st.number_input("FPS", 24, 60, 25, 1, key="w_fps")


# ---------------------------------------------------------------------------
# Режим longform — много сырого материала → один смонтированный ролик
# ---------------------------------------------------------------------------

if LONGFORM_MODE:
    st.header("📚 Длинный ролик из кучи материала")
    st.caption(
        "Загрузи все свои сырые клипы (например, из Meta-очков). LLM "
        "посмотрит, о чём каждый, и сам составит **связный 3-20 минутный** "
        "монтаж: уберёт повторы, лишнее, выстроит в правильном порядке."
    )

    lf_uploads = st.file_uploader(
        "Перетащи сюда все сырые видео",
        type=["mp4", "mov", "mkv", "m4v"],
        accept_multiple_files=True,
        key="lf_uploader",
    )

    lcol1, lcol2 = st.columns(2)
    lf_target_min = lcol1.slider(
        "Длина финального ролика (минут)",
        min_value=3, max_value=20, value=10, step=1,
        key="w_lf_target",
        help="Сколько минут должен длиться итоговый смонтированный ролик.",
    )
    lf_burn_subs = lcol2.checkbox(
        "🎤 Анимированные субтитры по всему ролику",
        value=False,
        key="w_lf_burn",
        help="На длинных видео обычно НЕ нужны — субтитры рассчитаны на "
             "TikTok-стиль. Включай если уверен.",
    )

    lf_use_visual = st.checkbox(
        "🖼 Визуальный анализ (CLIP) — учитывать что в кадре",
        value=False,
        key="w_lf_visual",
        help=(
            "Дополнительно гоняет каждый клип через CLIP-модель. LLM "
            "увидит не только текст, но и 'что на картинке' + насколько "
            "клипы похожи между собой, и не сложит подряд 5 одинаковых "
            "пейзажей. Первый запуск скачивает модель ~600 МБ."
        ),
    )

    if not st.session_state.w_use_llm:
        st.warning(
            "⚠️ Без LLM этот режим работает как «сшиватель в порядке загрузки» — "
            "без умного отбора и нарратива. Включи **«Искать повторы / "
            "перезапуски»** в сайдбаре, чтобы LLM сам решил, что оставить."
        )

    if lf_uploads:
        st.info(f"Загружено: **{len(lf_uploads)}** клипов.")
        if st.button("🎬 Собрать длинный ролик",
                      type="primary", key="btn_build_longform",
                      use_container_width=True):
            try:
                cfg = _build_cfg_from_widgets()
                if not st.session_state.work_dir:
                    st.session_state.work_dir = tempfile.mkdtemp(prefix="ailong_")
                work = Path(st.session_state.work_dir)

                src_paths = []
                for up in lf_uploads:
                    p = work / up.name
                    p.write_bytes(up.getbuffer())
                    src_paths.append(p)

                analyzer = None
                if cfg.use_llm:
                    from app.analyzer import get_analyzer
                    try:
                        analyzer = get_analyzer(provider=cfg.llm_provider)
                    except (RuntimeError, ImportError) as e:
                        st.warning(f"LLM недоступен ({e}). Будет fallback.")

                # Stage 1: per-source pipeline
                sources = []
                prog = st.progress(0.0, text="Готовлюсь…")
                for i, sp in enumerate(src_paths):
                    prog.progress(
                        i / max(1, len(src_paths)),
                        text=f"📼 ({i+1}/{len(src_paths)}) Обрабатываю {sp.name}…",
                    )
                    sv = process_one_source(
                        video_path=sp, work_dir=work,
                        pause_threshold_sec=cfg.pause_threshold_sec,
                        silence_threshold_db=cfg.silence_threshold_db,
                        silence_min_duration_sec=cfg.silence_min_duration_sec,
                        cut_padding_sec=cfg.cut_padding_sec,
                        filler_words=cfg.filler_words,
                        frame_rate=cfg.frame_rate,
                        whisper_model=cfg.whisper_model_size,
                        whisper_language=cfg.whisper_language,
                        whisper_device=cfg.whisper_device,
                        whisper_compute_type=cfg.whisper_compute_type,
                        merge_bridge_gap_sec=cfg.merge_bridge_gap_sec,
                        min_clip_sec=cfg.min_clip_sec,
                        filler_snap_window_sec=cfg.filler_snap_window_sec,
                        analyzer=None,  # highlights не нужны для longform
                    )
                    sources.append(sv)

                # (опционально) визуальный анализ через CLIP
                visual_features = None
                if lf_use_visual:
                    prog.progress(
                        0.6,
                        text="🖼 Анализирую кадры через CLIP (может занять пару минут)…",
                    )
                    try:
                        from app.visual_analyzer import analyze_batch
                        visual_features = analyze_batch(
                            video_paths=src_paths,
                            work_dir=work,
                            n_keyframes=2,
                        )
                    except RuntimeError as e:
                        st.warning(f"Визуальный анализ пропущен: {e}")
                    except Exception as e:
                        st.warning(f"Визуальный анализ упал: {e}. Продолжаю без него.")

                # Stage 2: summarize each source
                prog.progress(0.7, text="🧠 LLM суммаризует каждый клип…")
                summaries = summarize_sources(
                    sources, analyzer=analyzer,
                    visual_features=visual_features,
                )

                # Stage 3: plan the edit
                prog.progress(0.85, text="📋 LLM планирует монтаж…")
                plan = plan_longform_edit(
                    summaries, analyzer=analyzer,
                    target_minutes=float(lf_target_min),
                )

                # Stage 4: render
                prog.progress(0.9, text=f"🎬 Рендерю {plan.title!r}…")
                out_path = work / "longform_edit.mp4"
                render_longform(
                    plan=plan,
                    output_path=out_path,
                    work_dir=work,
                    quality="normal",
                    use_hw=True,
                    burn_subs=lf_burn_subs,
                    subs_style="minimal",
                    sequence_width=cfg.sequence_width,
                    sequence_height=cfg.sequence_height,
                )
                prog.progress(1.0, text="✅ Готово")
                st.session_state["_lf_path"] = str(out_path)
                st.session_state["_lf_title"] = plan.title
                st.session_state["_lf_summary"] = plan.summary
                st.session_state["_lf_clips"] = [
                    (c.source_path.name, c.duration) for c in plan.clips
                ]
                st.session_state["_lf_dropped"] = [
                    s.source.path.name for s in plan.dropped
                ]
                st.rerun()
            except Exception as e:
                st.error(f"Сборка не получилась: {e}")
                import traceback
                with st.expander("🔍 Подробности"):
                    st.code(traceback.format_exc())

    # Готовый длинный ролик
    lf_path = st.session_state.get("_lf_path")
    if lf_path and Path(lf_path).exists():
        p = Path(lf_path)
        size_mb = p.stat().st_size / 1024 / 1024
        title = st.session_state.get("_lf_title", "Монтаж")
        summary = st.session_state.get("_lf_summary", "")
        st.success(f"✅ Готово: **{title}** ({size_mb:.1f} МБ)")
        if summary:
            st.caption(f"💬 {summary}")
        st.video(lf_path)
        st.download_button(
            f"📥 Скачать {p.name}",
            data=p.read_bytes(),
            file_name=p.name,
            mime="video/mp4",
            type="primary",
            use_container_width=True,
            key="dl_longform",
        )

        clips = st.session_state.get("_lf_clips", [])
        dropped = st.session_state.get("_lf_dropped", [])
        with st.expander(f"🎯 Что попало в ролик ({len(clips)} клипов)"):
            for i, (name, dur) in enumerate(clips, 1):
                st.markdown(f"**#{i}. {name}** — {dur:.0f} с")
        if dropped:
            with st.expander(f"🗑 Что LLM выкинул ({len(dropped)} клипов)"):
                for name in dropped:
                    st.markdown(f"- {name}")

    st.stop()


# ---------------------------------------------------------------------------
# Режим reel — несколько видео → один шортс
# ---------------------------------------------------------------------------

if REEL_MODE:
    st.header("🎞 Сборка одного шортса из нескольких видео")
    st.caption(
        "Загрузи несколько коротких видосов. LLM найдёт лучшие моменты в каждом, "
        "склеит их в один ролик с анимированными субтитрами."
    )

    reel_uploads = st.file_uploader(
        "Перетащи несколько видео сюда",
        type=["mp4", "mov", "mkv", "m4v"],
        accept_multiple_files=True,
        key="reel_uploader",
    )

    rcol1, rcol2, rcol3 = st.columns(3)
    target_dur = rcol1.number_input(
        "Длина шортса (сек)", 15, 180, 60, 5,
        key="w_reel_target",
        help="Сколько секунд должен длиться финальный ролик.",
    )
    max_per_source = rcol2.number_input(
        "Макс. кусков с одного видео", 1, 5, 2, 1,
        key="w_reel_max_per_src",
    )
    ordering = rcol3.selectbox(
        "Порядок",
        ["confidence", "chronological"],
        format_func=lambda x: {
            "confidence": "🏆 По уверенности",
            "chronological": "📅 По порядку загрузки",
        }[x],
        key="w_reel_ordering",
    )

    rcol4, rcol5 = st.columns(2)
    reel_burn_subs = rcol4.checkbox(
        "🎤 Анимированные субтитры в финальном ролике",
        value=True,
        key="w_reel_burn",
    )
    reel_sub_style = rcol5.selectbox(
        "Стиль", ["tiktok", "neon", "minimal"],
        format_func=lambda s: {
            "tiktok": "TikTok", "neon": "Neon", "minimal": "Minimal",
        }[s],
        key="w_reel_style",
        disabled=not reel_burn_subs,
    )

    if not st.session_state.w_use_llm:
        st.warning(
            "⚠️ Для умного отбора лучших моментов рекомендую включить "
            "**«Искать повторы / перезапуски»** в сайдбаре. Без LLM брать "
            "будем первые куски каждого видоса по очереди — не так эффектно."
        )

    if reel_uploads and len(reel_uploads) >= 1:
        st.info(f"Загружено: **{len(reel_uploads)}** видео.")
        if st.button("🎬 Собрать шортс", type="primary",
                      key="btn_build_reel", use_container_width=True):
            try:
                cfg = _build_cfg_from_widgets()
                # Per-session temp dir
                if not st.session_state.work_dir:
                    st.session_state.work_dir = tempfile.mkdtemp(prefix="aireel_")
                work = Path(st.session_state.work_dir)

                # Save uploaded files to disk
                src_paths = []
                for up in reel_uploads:
                    p = work / up.name
                    p.write_bytes(up.getbuffer())
                    src_paths.append(p)

                # Analyzer
                analyzer = None
                if cfg.use_llm:
                    from app.analyzer import get_analyzer
                    try:
                        analyzer = get_analyzer(provider=cfg.llm_provider)
                    except (RuntimeError, ImportError) as e:
                        st.warning(f"LLM недоступен: {e}. Beру по чуть-чуть из каждого.")

                # Per-source processing with progress bar
                sources = []
                prog = st.progress(0.0, text="Готовлюсь…")
                for i, sp in enumerate(src_paths):
                    prog.progress(
                        i / len(src_paths),
                        text=f"📼 Обрабатываю {sp.name} ({i+1}/{len(src_paths)})…",
                    )
                    sv = process_one_source(
                        video_path=sp, work_dir=work,
                        pause_threshold_sec=cfg.pause_threshold_sec,
                        silence_threshold_db=cfg.silence_threshold_db,
                        silence_min_duration_sec=cfg.silence_min_duration_sec,
                        cut_padding_sec=cfg.cut_padding_sec,
                        filler_words=cfg.filler_words,
                        frame_rate=cfg.frame_rate,
                        whisper_model=cfg.whisper_model_size,
                        whisper_language=cfg.whisper_language,
                        whisper_device=cfg.whisper_device,
                        whisper_compute_type=cfg.whisper_compute_type,
                        merge_bridge_gap_sec=cfg.merge_bridge_gap_sec,
                        min_clip_sec=cfg.min_clip_sec,
                        filler_snap_window_sec=cfg.filler_snap_window_sec,
                        analyzer=analyzer,
                    )
                    sources.append(sv)
                prog.progress(1.0, text="Все видео обработаны")

                # Plan
                plan = select_clips_for_reel(
                    sources=sources,
                    target_duration_sec=float(target_dur),
                    ordering=ordering,
                    max_per_source=int(max_per_source),
                )
                if not plan.clips:
                    st.error("Не получилось набрать клипов. Попробуй с LLM или загрузи больше видео.")
                else:
                    # Sanity-check: если суммарная длина клипов сильно
                    # меньше цели — это значит LLM выбрал слишком короткие
                    # моменты, лучше показать предупреждение.
                    if plan.total_duration < target_dur * 0.5:
                        st.warning(
                            f"⚠️ Итоговая длина {plan.total_duration:.1f} с — "
                            f"меньше половины цели {target_dur:.0f} с. LLM "
                            f"подобрал слишком короткие куски. Попробуй "
                            f"перезапустить или загрузить больше материала."
                        )
                    st.success(
                        f"Отобрано **{len(plan.clips)}** клипов, "
                        f"итого ~{plan.total_duration:.0f} с"
                    )
                    # Render
                    out_path = work / "best_reel.mp4"
                    with st.spinner("Рендерю финальный шортс…"):
                        render_reel(
                            plan=plan,
                            output_path=out_path,
                            work_dir=work,
                            quality="normal",
                            use_hw=True,  # always HW for reels — это шортсы
                            burn_subs=reel_burn_subs,
                            subs_style=reel_sub_style,
                            sequence_width=cfg.sequence_width,
                            sequence_height=cfg.sequence_height,
                        )
                    st.session_state["_reel_path"] = str(out_path)
                    st.session_state["_reel_plan_titles"] = [
                        (c.title, c.reason, c.confidence, c.duration,
                         c.source_path.name)
                        for c in plan.clips
                    ]
                    st.rerun()
            except Exception as e:
                st.error(f"Не получилось собрать шортс: {e}")
                import traceback
                with st.expander("🔍 Подробности"):
                    st.code(traceback.format_exc())

    # Готовый шортс (если есть)
    reel_path = st.session_state.get("_reel_path")
    if reel_path and Path(reel_path).exists():
        p = Path(reel_path)
        size_mb = p.stat().st_size / 1024 / 1024
        st.success(f"✅ Шортс готов: **{p.name}** ({size_mb:.1f} МБ)")
        st.video(reel_path)
        st.download_button(
            f"📥 Скачать {p.name}",
            data=p.read_bytes(),
            file_name=p.name,
            mime="video/mp4",
            type="primary",
            use_container_width=True,
            key="dl_reel",
        )
        # Покажем что попало в финал
        titles = st.session_state.get("_reel_plan_titles", [])
        if titles:
            total_dur = sum(t[3] for t in titles)
            with st.expander(
                f"🎯 Что попало в шортс ({len(titles)} клипов, ~{total_dur:.0f} с)"
            ):
                for i, item in enumerate(titles, 1):
                    # Tuple format: (title, reason, conf, duration, source_name)
                    if len(item) == 5:
                        title, reason, conf, dur, src_name = item
                        st.markdown(
                            f"**#{i}. {title}** — `{reason}`, "
                            f"уверенность {int(conf*100)}%, "
                            f"**длительность: {dur:.1f} с**, "
                            f"из *{src_name}*"
                        )
                    else:  # legacy format from older session
                        title, reason, conf = item[:3]
                        st.markdown(
                            f"**#{i}. {title}** — `{reason}`, "
                            f"уверенность {int(conf*100)}%"
                        )

    st.stop()  # ниже идёт single-video flow — он не нужен в reel-режиме


# ---------------------------------------------------------------------------
# Шаг 1 — загрузка
# ---------------------------------------------------------------------------

st.header("1. Загрузка видео")

uploaded = st.file_uploader(
    "Перетащи видео сюда",
    type=["mp4", "mov", "mkv", "m4v"],
    accept_multiple_files=False,
    label_visibility="collapsed",
)

if uploaded is not None and uploaded.name != st.session_state.uploaded_name:
    # Новый файл — обнуляем всё.
    if st.session_state.work_dir:
        shutil.rmtree(st.session_state.work_dir, ignore_errors=True)
    work = _new_workdir()
    video_path = work / uploaded.name
    video_path.write_bytes(uploaded.getbuffer())

    st.session_state.video_path = str(video_path)
    st.session_state.uploaded_name = uploaded.name
    st.session_state.work_dir = str(work)
    st.session_state.processed = False
    st.session_state.transcript = None
    st.session_state.silences = None
    st.session_state.edl = None
    st.session_state.auto_edl = None
    st.session_state.keep_decisions = {}
    st.session_state.highlights = None
    st.session_state.highlights_raw = None
    st.session_state.highlights_searched = False

if st.session_state.video_path:
    st.success(f"Загружено: **{st.session_state.uploaded_name}**")
    st.video(st.session_state.video_path)


# ---------------------------------------------------------------------------
# Шаг 2 — обработка
# ---------------------------------------------------------------------------

if st.session_state.video_path:
    st.header("2. Обработка")
    if st.button("▶️ Запустить пайплайн", type="primary", key="btn_run"):
        try:
            check_ffmpeg_available()
        except FFmpegError as e:
            st.error(str(e))
            st.stop()

        cfg = _build_cfg_from_widgets()
        video_path = Path(st.session_state.video_path)
        work = Path(st.session_state.work_dir)
        wav = work / (video_path.stem + ".wav")

        with st.status("Работаю…", expanded=True) as status:
            try:
                st.write("📢 Извлекаю аудио…")
                extract_audio(video_path, wav)

                st.write(f"🗣️ Распознаю речь (faster-whisper, {cfg.whisper_model_size})…")
                transcript = transcribe(
                    audio_path=wav,
                    model_size=cfg.whisper_model_size,
                    language=cfg.whisper_language,
                    device=cfg.whisper_device,
                    compute_type=cfg.whisper_compute_type,
                    progress_print=False,
                )

                st.write(f"🤫 Ищу тишину (порог {cfg.silence_threshold_db} дБ)…")
                silences = detect_silences(
                    audio_path=wav,
                    min_duration_sec=cfg.silence_min_duration_sec,
                    threshold_db=cfg.silence_threshold_db,
                )

                st.write("✂️ Собираю список резов…")
                source_duration = get_media_duration(video_path)
                edl = build_edl(
                    transcript=transcript,
                    source_path=str(video_path),
                    pause_threshold_sec=cfg.pause_threshold_sec,
                    cut_padding_sec=cfg.cut_padding_sec,
                    filler_words=cfg.filler_words,
                    frame_rate=cfg.frame_rate,
                    silences=silences,
                    source_duration=source_duration,
                    merge_bridge_gap_sec=cfg.merge_bridge_gap_sec,
                    min_clip_sec=cfg.min_clip_sec,
                    filler_snap_window_sec=cfg.filler_snap_window_sec,
                )

                if cfg.use_llm:
                    st.write(f"🧠 LLM-анализ ({cfg.llm_provider})…")
                    try:
                        from app.analyzer import get_analyzer
                        analyzer = get_analyzer(provider=cfg.llm_provider)
                        llm_decisions = analyzer.analyze_transcript(
                            transcript,
                            chunk_size=cfg.llm_chunk_size,
                            overlap=cfg.llm_chunk_overlap,
                            progress_print=False,
                        )
                        if llm_decisions:
                            combined = merge_removals(
                                list(edl.removals) + llm_decisions,
                                bridge_gap_sec=cfg.merge_bridge_gap_sec,
                            )
                            edl.removals = combined
                            edl.clips = build_keep_clips(
                                total_duration=edl.source_duration,
                                removals=combined,
                                min_clip_sec=cfg.min_clip_sec,
                            )
                    except (RuntimeError, ImportError) as e:
                        st.warning(f"LLM-шаг пропущен: {e}")

                st.write("📦 Экспортирую FCPXML / EDL / SRT…")
                _export_artifacts(edl, transcript, video_path, work, cfg)

                # Сохраняем в session_state.
                st.session_state.transcript = transcript
                st.session_state.silences = silences
                st.session_state.edl = edl
                # Базовый «авто-EDL», к которому можно сбросить состояние.
                st.session_state.auto_edl = EditDecisionList(
                    source_path=edl.source_path,
                    source_duration=edl.source_duration,
                    frame_rate=edl.frame_rate,
                    removals=list(edl.removals),
                    clips=list(edl.clips),
                )
                # Сбрасываем все «решения по резам» к True (резать всё).
                # ВАЖНО — также чистим состояния старых чекбоксов из
                # session_state, иначе они «помнят» галочки от прошлого
                # запуска и могут влиять на новый.
                stale = [k for k in st.session_state.keys() if isinstance(k, str) and k.startswith("chk_r_")]
                for k in stale:
                    del st.session_state[k]
                st.session_state.keep_decisions = {
                    _decision_key(r): True for r in edl.removals
                }
                st.session_state.processed = True
                status.update(label="✅ Готово!", state="complete", expanded=False)
            except Exception as e:
                status.update(label=f"❌ Ошибка: {e}", state="error")
                raise


# ---------------------------------------------------------------------------
# Шаг 3 — результат, редактор, скачивание
# ---------------------------------------------------------------------------

if st.session_state.processed and st.session_state.edl is not None:
    edl: EditDecisionList = st.session_state.edl
    transcript: TranscriptionResult = st.session_state.transcript
    work = Path(st.session_state.work_dir)
    video_path = Path(st.session_state.video_path)
    stem = video_path.stem

    st.header("3. Результат")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Исходник", f"{edl.source_duration:.1f} с")
    c2.metric("После реза", f"{edl.total_kept:.1f} с")
    pct = (edl.total_kept / edl.source_duration) * 100 if edl.source_duration else 0
    c3.metric("Осталось", f"{pct:.0f}%")
    c4.metric("Резов", len(edl.removals))

    st.subheader("Скачать файлы")
    files = [
        ("fcpxml", f"{stem}.fcpxml", "FCPXML — для Resolve / Premiere / FCP"),
        ("edl", f"{stem}.edl", "CMX 3600 EDL"),
        ("srt", f"{stem}.srt", "Субтитры под обрезку"),
        ("srt2", f"{stem}.source.srt", "Субтитры под исходник"),
        ("ass", f"{stem}.ass", "Анимированные субтитры ASS (для NLE)"),
        ("edl_json", f"{stem}.edl.json", "EDL JSON (внутренний)"),
        ("tr_json", f"{stem}.transcript.json", "Транскрипт JSON"),
    ]
    cols = st.columns(3)
    for i, (slot, name, label) in enumerate(files):
        p = work / name
        if p.exists():
            with cols[i % 3]:
                st.download_button(
                    f"📥 {label}",
                    data=p.read_bytes(),
                    file_name=name,
                    use_container_width=True,
                    key=f"dl_{slot}",
                )

    # ---- Рендер готового MP4 ----
    st.divider()
    st.subheader("🎥 Готовое видео (рендер)")
    st.caption(
        "FCPXML / EDL — это инструкции для монтажки. Если нужно "
        "просто скачать **готовый mp4-файл** (без открытия Resolve), "
        "FFmpeg вырежет и склеит куски прямо здесь. Качество настраивается."
    )

    render_stem = f"{stem}_edited"
    rendered_path = work / f"{render_stem}.mp4"

    rcol1, rcol2 = st.columns([2, 2])
    quality = rcol1.selectbox(
        "Качество",
        ["draft", "normal", "high"],
        index=1,
        key="w_render_quality",
        format_func=lambda q: {
            "draft": "Черновое (быстро)",
            "normal": "Обычное (~1×)",
            "high": "Высокое (медленно)",
        }[q],
        help="Черновое — для просмотра. Обычное — для соцсетей. Высокое — для архива.",
    )
    use_hw = rcol2.checkbox(
        "Аппаратный кодер (быстро)",
        value=False,
        key="w_render_hw",
        help="Mac videotoolbox: рендерит в 3-5 раз быстрее, но качество немного ниже "
             "при том же размере файла.",
    )

    # Анимированные субтитры
    scol1, scol2 = st.columns([2, 2])
    burn_subs = scol1.checkbox(
        "🎤 Анимированные субтитры (по словам)",
        value=False,
        key="w_burn_subs",
        help="Каждое слово появляется с pop-in анимацией в момент произнесения. "
             "Стиль TikTok/Reels.",
    )
    sub_style = scol2.selectbox(
        "Стиль субтитров",
        list(ANIM_SUB_PRESETS.keys()),
        index=0,
        key="w_sub_style",
        format_func=lambda s: {
            "tiktok": "TikTok (белые, жирные)",
            "neon": "Neon (жёлтые с фиолетовым)",
            "minimal": "Minimal (тонкие)",
        }.get(s, s),
        disabled=not burn_subs,
    )

    render_clicked = st.button(
        "▶️ Отрендерить",
        type="primary",
        key="btn_render",
        use_container_width=True,
    )

    if render_clicked:
        cfg = _build_cfg_from_widgets()
        prog_bar = st.progress(0.0, text="Готовлю первый кадр…")

        def _on_progress(done: int, total: int) -> None:
            pct = done / total
            prog_bar.progress(pct, text=f"Рендерю кусок {done}/{total}…")

        try:
            with st.spinner("FFmpeg работает — это может занять минуту-другую..."):
                render_video(
                    edl=edl,
                    source_video=video_path,
                    output_path=rendered_path,
                    work_dir=work,
                    quality=quality,
                    use_hw=use_hw,
                    progress_callback=_on_progress,
                )

                # Опциональный пасс — вшиваем анимированные субтитры.
                if burn_subs:
                    prog_bar.progress(1.0, text="🎤 Генерирую субтитры…")
                    ass_path = work / f"{stem}.ass"
                    # Файл .ass пишется ВСЕГДА — даже если burn'нуть в видео
                    # не получится (нет libass), пользователь сможет его
                    # скачать и импортнуть в Resolve/Premiere вручную.
                    write_animated_subs(
                        transcript=transcript,
                        output_path=ass_path,
                        style=sub_style,
                        width=cfg.sequence_width,
                        height=cfg.sequence_height,
                        clips=edl.clips,
                    )
                    prog_bar.progress(1.0, text="🔥 Вшиваю субтитры в видео…")
                    subbed_path = work / f"{stem}_edited_subs.mp4"
                    try:
                        _, ffmpeg_log = burn_subtitles(
                            input_video=rendered_path,
                            ass_file=ass_path,
                            output_path=subbed_path,
                            quality=quality,
                            use_hw=use_hw,
                            return_stderr=True,
                        )
                        # Подменяем основной выходной mp4 на версию с субтитрами.
                        rendered_path.unlink()
                        subbed_path.rename(rendered_path)
                        # libass пишет warnings даже на успехе (например,
                        # «font not found — using substitute»). Сохраним
                        # для отображения в expander'е ниже.
                        if ffmpeg_log and ffmpeg_log.strip():
                            st.session_state["_ffmpeg_subs_log"] = ffmpeg_log.strip()
                        else:
                            st.session_state.pop("_ffmpeg_subs_log", None)
                    except FileNotFoundError:
                        raise
                    except Exception as burn_err:
                        # Burn-in упал, но рендер mp4 и .ass файл остались.
                        # Покажем понятное предупреждение вместо стек-трейса
                        # и оставим .ass доступным как fallback.
                        st.warning(
                            f"Вшить субтитры в видео не получилось:\n\n{burn_err}\n\n"
                            f"💡 Вместо этого скачай **`{ass_path.name}`** ниже — "
                            f"импортни в DaVinci Resolve (File → Import → Subtitle), "
                            f"и анимация заработает там."
                        )

            prog_bar.progress(1.0, text="✅ Готово")
            st.session_state["_render_msg"] = (
                f"Видео отрендерено: {rendered_path.name} "
                f"({rendered_path.stat().st_size / 1024 / 1024:.1f} МБ)"
                + (" + субтитры" if burn_subs else "")
            )
            st.rerun()
        except Exception as e:
            st.error(f"Ошибка рендера: {e}")

    # Показать toast, если был успешный рендер.
    if st.session_state.get("_render_msg"):
        st.toast(st.session_state.pop("_render_msg"), icon="🎥")

    # Диагностический лог FFmpeg — пригождается, когда subs не появляются
    # без явной ошибки (libass пишет в stderr warnings про шрифты).
    if st.session_state.get("_ffmpeg_subs_log"):
        with st.expander("🔍 Лог FFmpeg (диагностика субтитров)", expanded=False):
            st.code(st.session_state["_ffmpeg_subs_log"], language="text")
            st.caption(
                "Если видишь `Glyph not found` или `fontselect: failed` — "
                "у libass проблема с поиском шрифта. Пришли этот текст мне, "
                "разберём."
            )

    # Кнопка скачивания появляется только когда файл реально есть.
    if rendered_path.exists():
        size_mb = rendered_path.stat().st_size / 1024 / 1024
        st.success(f"✅ Готовый MP4 на диске: **{rendered_path.name}** ({size_mb:.1f} МБ)")
        st.download_button(
            f"📥 Скачать {rendered_path.name}",
            data=rendered_path.read_bytes(),
            file_name=f"{render_stem}.mp4",
            mime="video/mp4",
            type="primary",
            key="dl_rendered",
            use_container_width=True,
        )

    # ---- Топ-моменты для шортсов (LLM) ----
    st.divider()
    st.subheader("🚀 Топ-моменты для шортсов")
    st.caption(
        "LLM прочитает транскрипт и найдёт самостоятельные «цитатные» куски "
        "(20-75 сек), пригодные как готовые TikTok/Reels/Shorts. "
        "Нужен включённый LLM-анализ в сайдбаре."
    )

    if not st.session_state.w_use_llm:
        st.info(
            "🛈 Чтобы искать топ-моменты, включи **«Искать повторы / "
            "перезапуски»** в сайдбаре (нужен бесплатный Gemini-ключ)."
        )
    else:
        hcol1, hcol2, hcol3 = st.columns([1, 2, 2])
        target_count = hcol1.number_input(
            "Клипов",
            min_value=1, max_value=10, value=3, step=1,
            key="w_hl_count",
        )
        min_dur = hcol2.slider(
            "Мин. длина (сек)", 5, 30, 10, step=1,
            key="w_hl_min",
            help="Понизь до 5, если LLM ничего не находит — может, у тебя короткое видео.",
        )
        max_dur = hcol3.slider(
            "Макс. длина (сек)", 20, 120, 60, step=5,
            key="w_hl_max",
        )
        find_clicked = st.button(
            "🔍 Найти топ-моменты",
            type="primary",
            key="btn_find_highlights",
            use_container_width=True,
        )

        if find_clicked:
            try:
                from app.analyzer import get_analyzer
                cfg = _build_cfg_from_widgets()
                with st.spinner("LLM смотрит транскрипт…"):
                    analyzer = get_analyzer(provider=cfg.llm_provider)
                    highlights, raw_response = extract_highlights_with_raw(
                        transcript=transcript,
                        analyzer=analyzer,
                        target_count=int(target_count),
                        min_duration_sec=float(min_dur),
                        max_duration_sec=float(max_dur),
                    )
                st.session_state.highlights = highlights
                st.session_state.highlights_raw = raw_response
                st.session_state.highlights_searched = True
                st.rerun()
            except (RuntimeError, ValueError) as e:
                st.error(f"LLM-шаг не сработал: {e}")
            except ImportError as e:
                st.error(f"SDK не установлен: {e}")
            except Exception as e:
                # Защита от любых других ошибок — иначе они утекали молча
                st.error(f"Неожиданная ошибка LLM: {type(e).__name__}: {e}")

        # Видимое сообщение если поиск был, но ничего не нашлось.
        if st.session_state.highlights_searched and not st.session_state.highlights:
            st.warning(
                "🤷 LLM не нашёл подходящих моментов. Что можно попробовать:\n"
                "- Понизить «Мин. длину» до 5 секунд\n"
                "- Увеличить «Макс. длину»\n"
                "- Запустить ещё раз (LLM иногда отвечает по-разному)\n"
                "- Открыть «Сырой ответ LLM» ниже — там увидишь что Gemini "
                "вернул на самом деле"
            )

        # Debug expander — показывает сырой ответ LLM, помогает понять
        # почему карточек нет.
        if st.session_state.highlights_raw:
            with st.expander("🔍 Сырой ответ LLM (для диагностики)", expanded=False):
                st.code(st.session_state.highlights_raw, language="json")

        # Отображение найденных моментов карточками.
        if st.session_state.highlights:
            for i, h in enumerate(st.session_state.highlights):
                with st.container(border=True):
                    row1c1, row1c2 = st.columns([4, 1])
                    row1c1.markdown(
                        f"### #{i+1}. {h.title}\n"
                        f"{REASON_LABELS_RU.get(h.reason, h.reason)} &nbsp;|&nbsp; "
                        f"`{_format_ts(h.start)} → {_format_ts(h.end)}` "
                        f"({h.duration:.0f} с) &nbsp;|&nbsp; "
                        f"уверенность: {int(h.confidence * 100)}%"
                    )

                    # Кнопка рендера именно этого клипа.
                    short_path = work / f"{stem}_short_{i+1}.mp4"
                    if row1c2.button(
                        "🎥 Отрендерить",
                        key=f"btn_render_short_{i}",
                        use_container_width=True,
                    ):
                        cfg = _build_cfg_from_widgets()
                        sub_edl = edl_for_highlight(edl, h)
                        if not sub_edl.clips:
                            st.error(
                                "Этот момент полностью попал в вырезанные паузы. "
                                "Странно — пришли мне номер момента."
                            )
                        else:
                            try:
                                with st.spinner(f"Рендерю шортс #{i+1}…"):
                                    render_video(
                                        edl=sub_edl,
                                        source_video=video_path,
                                        output_path=short_path,
                                        work_dir=work,
                                        quality=st.session_state.get("w_render_quality", "normal"),
                                        use_hw=st.session_state.get("w_render_hw", False),
                                    )
                                st.toast(
                                    f"Шортс #{i+1} готов "
                                    f"({short_path.stat().st_size / 1024 / 1024:.1f} МБ)",
                                    icon="🎥",
                                )
                                st.rerun()
                            except Exception as e:
                                st.error(f"Ошибка рендера: {e}")

                    if short_path.exists():
                        st.download_button(
                            f"📥 Скачать шортс #{i+1} ({short_path.stat().st_size / 1024 / 1024:.1f} МБ)",
                            data=short_path.read_bytes(),
                            file_name=short_path.name,
                            mime="video/mp4",
                            key=f"dl_short_{i}",
                            use_container_width=True,
                            type="primary",
                        )

    # ---- Редактор транскрипта ----
    st.divider()
    st.subheader("Транскрипт и резы (редактируй вручную)")
    st.caption(
        "Каждая строка — либо реплика (выровнена слева), либо авто-рез "
        "(выделен). **Сними галочку**, чтобы ОСТАВИТЬ этот кусок в видео. "
        "Затем жми **«Пересобрать»** — перепишутся FCPXML / EDL / SRT с твоими правками."
    )

    # Если предыдущий запуск кнопки оставил toast'у — показать его.
    if st.session_state.get("_reexport_msg"):
        st.toast(st.session_state.pop("_reexport_msg"), icon="🔄")

    # Строки в хронологическом порядке (либо сегмент речи, либо рез).
    rows: list = []
    for r in edl.removals:
        rows.append(("cut", r.start, r))
    for s in transcript.segments:
        rows.append(("seg", s.start, s))
    rows.sort(key=lambda x: (x[1], 0 if x[0] == "cut" else 1))

    for kind, start, data in rows:
        if kind == "cut":
            key = _decision_key(data)
            row = st.container(border=True)
            with row:
                c1, c2 = st.columns([5, 1])
                c1.markdown(
                    f"✂️ **{_ru_reason(data.reason)}** &nbsp; "
                    f"`{_format_ts(data.start)} → {_format_ts(data.end)}` "
                    f"({data.duration:.2f} с)"
                )
                # True = резать (по умолчанию). False = оставить.
                cut_it = c2.checkbox(
                    "Резать",
                    value=st.session_state.keep_decisions.get(key, True),
                    key=f"chk_{key}",
                )
                st.session_state.keep_decisions[key] = cut_it
        else:
            st.markdown(
                f"<small>`{_format_ts(data.start)}`</small> &nbsp; {data.text}",
                unsafe_allow_html=True,
            )

    st.divider()
    bcol1, bcol2 = st.columns([1, 1])
    if bcol1.button("🔄 Пересобрать с моими правками", type="primary", key="btn_reexport"):
        cfg = _build_cfg_from_widgets()
        base = st.session_state.auto_edl
        # Берём ИСХОДНЫЙ список авто-резов и фильтруем по галочкам.
        kept_removals = [
            r for r in base.removals
            if st.session_state.keep_decisions.get(_decision_key(r), True)
        ]
        new_clips = build_keep_clips(
            total_duration=base.source_duration,
            removals=kept_removals,
            min_clip_sec=cfg.min_clip_sec,
        )
        new_edl = EditDecisionList(
            source_path=base.source_path,
            source_duration=base.source_duration,
            frame_rate=base.frame_rate,
            removals=kept_removals,
            clips=new_clips,
        )
        st.session_state.edl = new_edl
        _export_artifacts(new_edl, transcript, video_path, work, cfg)

        # Старый rendered mp4 теперь устарел — удалим, чтобы юзер
        # случайно не скачал предыдущую версию.
        stale_mp4 = work / f"{stem}_edited.mp4"
        if stale_mp4.exists():
            stale_mp4.unlink()

        kept_count = len(kept_removals)
        removed_count = len(base.removals) - kept_count
        # Сообщение для тоста переживёт st.rerun() через session_state.
        st.session_state["_reexport_msg"] = (
            f"Пересобрано: оставлено {kept_count} резов, отменено {removed_count}. "
            f"После реза: {new_edl.total_kept:.1f} с из {new_edl.source_duration:.1f} с."
        )
        st.rerun()

    if bcol2.button("↩️ Сбросить к авто-резам", key="btn_reset"):
        base = st.session_state.auto_edl
        st.session_state.edl = EditDecisionList(
            source_path=base.source_path,
            source_duration=base.source_duration,
            frame_rate=base.frame_rate,
            removals=list(base.removals),
            clips=list(base.clips),
        )
        # Чистим все старые состояния чекбоксов.
        stale = [k for k in st.session_state.keys() if isinstance(k, str) and k.startswith("chk_r_")]
        for k in stale:
            del st.session_state[k]
        st.session_state.keep_decisions = {
            _decision_key(r): True for r in base.removals
        }
        cfg = _build_cfg_from_widgets()
        _export_artifacts(st.session_state.edl, transcript, video_path, work, cfg)
        stale_mp4 = work / f"{stem}_edited.mp4"
        if stale_mp4.exists():
            stale_mp4.unlink()
        st.session_state["_reexport_msg"] = "Сброшено к авто-резам."
        st.rerun()


# ---------------------------------------------------------------------------
# Подвал
# ---------------------------------------------------------------------------

st.divider()
st.caption(
    "Всё локально. Видео не покидает твой компьютер — кроме случая, когда "
    "включён LLM-анализ. В этом случае в облако уходит ТОЛЬКО текст транскрипта, "
    "не само видео."
)

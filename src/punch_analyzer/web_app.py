"""Interface web (Gradio) : envoyer une vidéo, récupérer la vidéo annotée,
les chiffres de la séance, la chronologie des coups et le détail par coup.

Lancement : cvboxing (après pip install -e .) ou python -m punch_analyzer.web_app.
Le navigateur s'ouvre tout seul sur http://127.0.0.1:7860."""

from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from punch_analyzer.analysis_pipeline import analyze_video, strikes_table  # noqa: E402
from punch_analyzer.strike_detection import DEFAULT_EXTENSION_RATIO_THRESHOLD  # noqa: E402

# Palette Everforest dark hard
BG = "#1e2326"
SURFACE = "#272e33"
BORDER = "#414b50"
TEXT = "#d3c6aa"
MUTED = "#9da9a0"
GREEN = "#a7c080"

EXAMPLE_VIDEO = Path(__file__).resolve().parents[2] / "examples" / "directs_14s.mp4"


def _style_axes(ax):
    ax.set_facecolor(SURFACE)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)


def strike_timeline(result, offset_ms: int):
    """Chronologie des coups : une ligne par main, un point par coup.
    Plein = confirmé par la géométrie du bras, taille = vitesse du poignet."""
    fig, ax = plt.subplots(figsize=(10, 2.4), dpi=110)
    fig.patch.set_facecolor(SURFACE)
    _style_axes(ax)
    lanes = {"left": 1, "right": 0}
    for y in lanes.values():
        ax.axhline(y, color=BORDER, lw=0.8, zorder=1)
    for strike in result.strikes:
        x = (strike.timestamp_ms + offset_ms) / 1000
        y = lanes[strike.hand]
        size = 40 + max(0.0, strike.speed - 1.5) * 260
        color = GREEN if strike.hand == "left" else TEXT
        if strike.geometric_pass:
            ax.scatter(x, y, s=size, color=color, zorder=3)
        else:
            ax.scatter(x, y, s=size, facecolors="none", edgecolors=MUTED, lw=1.1, zorder=3)
    start = offset_ms / 1000
    ax.set_xlim(start, start + max(result.duration_s, 1))
    ax.set_ylim(-0.7, 1.7)
    ax.set_yticks([0, 1], ["droite", "gauche"])
    ax.set_xlabel("temps (s)", color=MUTED, fontsize=9)
    fig.tight_layout()
    return fig


def extension_plot(result, offset_ms: int):
    """Détail : extension des bras (1 = bras tendu). Un bras caché par le corps
    n'a pas de valeur, d'où les trous sur le bras éloigné de la caméra."""
    fig, ax = plt.subplots(figsize=(10, 2.8), dpi=110)
    fig.patch.set_facecolor(SURFACE)
    _style_axes(ax)
    ax.grid(axis="y", color=BORDER, lw=0.6)
    t = (result.extension["timestamp_ms"] + offset_ms) / 1000
    ax.plot(t, result.extension["right"], color=MUTED, lw=1.2, label="bras droit")
    # Le bras éloigné de la caméra est souvent caché : on comble les trous courts
    # (moins de 10 images), les longues absences restent visibles.
    left = result.extension["left"].interpolate(limit=10, limit_area="inside")
    ax.plot(t, left, color=GREEN, lw=1.6, label="bras gauche")
    ax.set_ylim(0.2, 1.05)
    ax.axhline(DEFAULT_EXTENSION_RATIO_THRESHOLD, color=BORDER, lw=1, ls="--")
    ax.set_xlabel("temps (s)", color=MUTED, fontsize=9)
    legend = ax.legend(loc="lower right", fontsize=8, frameon=False, ncol=2)
    for text in legend.get_texts():
        text.set_color(TEXT)
    fig.tight_layout()
    return fig


def stats_html(result) -> str:
    confirmed = [s for s in result.strikes if s.geometric_pass]
    left = sum(1 for s in confirmed if s.hand == "left")
    right = len(confirmed) - left
    top_speed = max((s.speed for s in confirmed), default=0)
    cards = [
        (str(len(confirmed)), f"coups confirmés sur {len(result.strikes)} détectés"),
        (f"{left} / {right}", "gauche / droite"),
        (f"{top_speed:.2f}", "vitesse max du poignet"),
        (f"{result.duration_s:.1f} s", "durée analysée"),
    ]
    items = "".join(
        f'<div class="stat"><span class="value">{value}</span><span class="label">{label}</span></div>'
        for value, label in cards
    )
    return f'<div class="stats">{items}</div>'


def run(video_path, start_s, end_s):
    if not video_path:
        raise gr.Error("Ajoute une vidéo d'abord.")
    start_ms = int(start_s * 1000) if start_s else None
    end_ms = int(end_s * 1000) if end_s else None
    if start_ms is not None and end_ms is not None and end_ms <= start_ms:
        raise gr.Error("La fin doit être après le début.")
    try:
        result = analyze_video(Path(video_path), start_ms, end_ms)
    except ValueError as error:
        raise gr.Error(str(error)) from error
    offset = start_ms or 0
    return (
        str(result.annotated_video),
        stats_html(result),
        strike_timeline(result, offset),
        strikes_table(result.strikes, offset),
        extension_plot(result, offset),
    )


CSS = f"""
.gradio-container {{ max-width: 1200px !important; margin: 0 auto !important; }}
#title h1 {{ font-size: 1.75rem; font-weight: 500; margin: 0; }}
#title p {{ color: {MUTED}; margin-top: 4px; }}
.note {{ color: {MUTED}; font-size: 0.875rem; }}
.stats {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }}
.stat {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; padding: 16px 20px;
         display: flex; flex-direction: column; gap: 4px; }}
.stat .value {{ font-size: 1.75rem; font-weight: 500; font-variant-numeric: tabular-nums; color: {TEXT}; }}
.stat .label {{ font-size: 0.8125rem; color: {MUTED}; }}
@media (max-width: 720px) {{ .stats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
"""

theme = gr.themes.Base(
    primary_hue=gr.themes.colors.green,
    font=[gr.themes.GoogleFont("Recursive"), "sans-serif"],
    font_mono=[gr.themes.GoogleFont("Recursive"), "monospace"],
).set(
    body_background_fill=BG,
    body_background_fill_dark=BG,
    body_text_color=TEXT,
    body_text_color_dark=TEXT,
    body_text_color_subdued=MUTED,
    body_text_color_subdued_dark=MUTED,
    block_background_fill=SURFACE,
    block_background_fill_dark=SURFACE,
    block_border_color=BORDER,
    block_border_color_dark=BORDER,
    block_label_text_color=MUTED,
    block_label_text_color_dark=MUTED,
    block_title_text_color=TEXT,
    block_title_text_color_dark=TEXT,
    border_color_primary=BORDER,
    border_color_primary_dark=BORDER,
    input_background_fill=BG,
    input_background_fill_dark=BG,
    button_primary_background_fill=TEXT,
    button_primary_background_fill_dark=TEXT,
    button_primary_background_fill_hover=MUTED,
    button_primary_background_fill_hover_dark=MUTED,
    button_primary_text_color=BG,
    button_primary_text_color_dark=BG,
    table_even_background_fill=SURFACE,
    table_even_background_fill_dark=SURFACE,
    table_odd_background_fill=BG,
    table_odd_background_fill_dark=BG,
    table_border_color=BORDER,
    table_border_color_dark=BORDER,
    table_row_focus=SURFACE,
    table_row_focus_dark=SURFACE,
    background_fill_secondary=SURFACE,
    background_fill_secondary_dark=SURFACE,
    background_fill_primary=BG,
    background_fill_primary_dark=BG,
    block_radius="12px",
    button_large_radius="8px",
)


def build_app() -> gr.Blocks:
    with gr.Blocks(title="CVBoxing") as app:
        gr.Markdown(
            "# CVBoxing\nAnalyse de frappe à partir d'une vidéo filmée en caméra fixe",
            elem_id="title",
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                video_in = gr.Video(label="Vidéo", sources=["upload"])
                with gr.Row():
                    start = gr.Number(label="Début (s)", value=None, minimum=0, precision=1)
                    end = gr.Number(label="Fin (s)", value=None, minimum=0, precision=1)
                analyze_button = gr.Button("Analyser", variant="primary")
                if EXAMPLE_VIDEO.exists():
                    gr.Examples([[str(EXAMPLE_VIDEO), None, None]], [video_in, start, end], label="Exemple")
                gr.Markdown(
                    "Directs uniquement pour l'instant, corps entier visible, vue de profil. "
                    "Compter environ 2 s de calcul par seconde de vidéo.",
                    elem_classes="note",
                )
            with gr.Column(scale=1):
                video_out = gr.Video(label="Vidéo annotée", interactive=False)
        stats = gr.HTML()
        timeline = gr.Plot(label="Coups dans le temps (plein : confirmé, taille : vitesse)")
        plot = gr.Plot(
            label="Extension des bras (1 : bras tendu, pointillés : seuil). "
            "Le bras caché par le corps n'a pas toujours de valeur"
        )
        table = gr.Dataframe(
            value=strikes_table([]), label="Coups détectés", interactive=False
        )
        analyze_button.click(run, [video_in, start, end], [video_out, stats, timeline, table, plot])
    return app


def main() -> None:
    build_app().launch(theme=theme, css=CSS, inbrowser=True)


if __name__ == "__main__":
    main()

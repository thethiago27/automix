"""Prévia rápida das transições (áudio resumido + painel diagnóstico PNG com espectrograma e curvas).

Inspirado diretamente no `reelbeat preview` (folha de contato rápida sem precisar ouvir o set inteiro).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..domain import MixPlan
from ..dsp import ensure_stereo, true_peak_limiter
from .engine import RenderResult, render_mix, save_audio


def extract_transitions_preview_audio(
    result: RenderResult,
    margin_seconds: float = 4.0,
    gap_seconds: float = 0.6,
) -> np.ndarray:
    """Recorta apenas os trechos ao redor de cada transição (com fade suave) para audição rápida."""
    sr = result.sr
    audio = ensure_stereo(result.audio)
    n_tot = audio.shape[1]
    margin = int(round(margin_seconds * sr))
    gap = np.zeros((2, int(round(gap_seconds * sr))), dtype=np.float32)
    fade = max(32, int(round(0.25 * sr)))

    if not result.transition_offsets:
        return audio[:, : min(n_tot, int(20 * sr))].copy()

    clips: list[np.ndarray] = []
    for idx, (s0, s1) in enumerate(result.transition_offsets):
        a = max(0, s0 - margin)
        b = min(n_tot, s1 + margin)
        seg = audio[:, a:b].copy()
        f = min(fade, seg.shape[1] // 4)
        if f > 1:
            w = np.linspace(0.0, 1.0, f, dtype=np.float32)[None, :]
            seg[:, :f] *= w
            seg[:, -f:] *= w[:, ::-1]
        clips.append(seg)
        if idx < len(result.transition_offsets) - 1:
            clips.append(gap)

    preview = np.concatenate(clips, axis=1)
    return true_peak_limiter(preview, sr, ceiling_db=-1.0)


def render_diagnostic_sheet(
    plan: MixPlan,
    result: RenderResult,
    output_png: str | Path,
) -> Path:
    """Gera painel PNG em modo escuro com espectrograma e curvas de EQ/fader/filtro de cada transição."""
    import librosa
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest = Path(output_png)
    dest.parent.mkdir(parents=True, exist_ok=True)
    n_tr = len(result.transitions)
    if n_tr == 0:
        fig, ax = plt.subplots(figsize=(10, 3), facecolor="#0d1117")
        ax.set_facecolor("#0d1117")
        ax.text(
            0.5, 0.5, "Mix com faixa única (sem transições)",
            color="#e6edf3", ha="center", va="center", fontsize=13,
        )
        ax.axis("off")
        fig.savefig(dest, dpi=140, bbox_inches="tight", facecolor="#0d1117")
        plt.close(fig)
        return dest

    fig, axes = plt.subplots(n_tr, 2, figsize=(15, 4.2 * n_tr), facecolor="#0d1117")
    if n_tr == 1:
        axes = np.array([axes])

    for i, (rtr, spec) in enumerate(zip(result.transitions, plan.transitions)):
        ax_spec = axes[i, 0]
        ax_curv = axes[i, 1]
        for ax in (ax_spec, ax_curv):
            ax.set_facecolor("#161b22")
            ax.tick_params(colors="#c9d1d9", labelsize=8)
            for spine in ax.spines.values():
                spine.set_color("#30363d")

        # 1. Mel-espectrograma da transição renderizada (só o trecho oficial da virada)
        tr_audio = rtr.audio[:, : rtr.audio.shape[1] - rtr.tail_samples]
        mono = 0.5 * (tr_audio[0] + tr_audio[1])
        mel = librosa.feature.melspectrogram(y=mono, sr=result.sr, n_fft=2048, hop_length=512, n_mels=96)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        dur = tr_audio.shape[1] / float(result.sr)
        ax_spec.imshow(mel_db, origin="lower", aspect="auto", cmap="magma", extent=[0.0, dur, 0, 96])
        imp = spec.metrics.get("ddsp_improvement_pct", 0.0)
        title_l = (
            f"{rtr.from_id} → {rtr.to_id} | {rtr.style} ({spec.beats} batidas, "
            f"{rtr.ramp.bpm_start:.1f}→{rtr.ramp.bpm_end:.1f} BPM) | DDSP {imp:+.1f}%"
        )
        ax_spec.set_title(title_l, color="#f0f6fc", fontsize=10, fontweight="bold", pad=8)
        ax_spec.set_xlabel("Tempo da transição (s)", color="#8b949e", fontsize=8)
        ax_spec.set_ylabel("Bandas Mel (Graves → Agudos)", color="#8b949e", fontsize=8)

        # 2. Curvas de automação (Faders, Bass Swap LR4 e Color Filter)
        c = rtr.curves
        u = np.asarray(c.u) * spec.beats
        ax_curv.plot(u, c.gain_a, color="#58a6ff", lw=2.2, label="Fader A")
        ax_curv.plot(u, c.gain_b, color="#f78166", lw=2.2, label="Fader B")
        ax_curv.plot(u, c.eq_a_low, color="#3fb950", lw=1.7, ls="--", label="EQ Low A")
        ax_curv.plot(u, c.eq_b_low, color="#d2a8ff", lw=1.7, ls="--", label="EQ Low B")
        ax_curv.plot(u, c.eq_a_mid, color="#79c0ff", lw=1.1, ls=":", alpha=0.85, label="EQ Mid A")
        ax_curv.plot(u, c.eq_b_mid, color="#ffa657", lw=1.1, ls=":", alpha=0.85, label="EQ Mid B")
        if max(abs(x) for x in c.filter_a_knob) > 0.03 or max(abs(x) for x in c.filter_b_knob) > 0.03:
            ax_curv.plot(u, c.filter_a_knob, color="#ff7b72", lw=1.4, ls="-.", label="Filter A")
            ax_curv.plot(u, c.filter_b_knob, color="#e3b341", lw=1.4, ls="-.", label="Filter B")

        ax_curv.axhline(0.0, color="#30363d", lw=0.8)
        ax_curv.set_ylim(-0.95, 1.25)
        ax_curv.set_title(
            f"Curvas ML/DDSP (kick shift: {rtr.kick_shift_samples} samp, conf: {rtr.kick_confidence:.2f})",
            color="#f0f6fc", fontsize=10, pad=8,
        )
        ax_curv.set_xlabel("Batidas na transição", color="#8b949e", fontsize=8)
        ax_curv.set_ylabel("Ganho / Knob", color="#8b949e", fontsize=8)
        ax_curv.grid(color="#21262d", lw=0.6)
        ax_curv.legend(
            loc="lower center", ncol=4, fontsize=7,
            facecolor="#0d1117", edgecolor="#30363d", labelcolor="#c9d1d9",
        )

    fig.suptitle(
        f"AutoMix DJ — Diagnóstico | Master: {result.lufs:.1f} LUFS | True Peak: {result.true_peak_db:.1f} dBTP",
        color="#ffffff", fontsize=12, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(dest, dpi=140, facecolor="#0d1117")
    plt.close(fig)
    return dest


def render_preview(
    plan: MixPlan,
    base_dir: Path | None,
    output_audio: str | Path,
    output_png: str | Path,
    margin_seconds: float = 4.0,
) -> tuple[Path, Path, RenderResult]:
    """Renderiza prévia das transições (áudio) + folha diagnóstica espectral (PNG)."""
    result = render_mix(plan, base_dir=base_dir)
    preview_audio = extract_transitions_preview_audio(result, margin_seconds=margin_seconds)
    audio_path = save_audio(preview_audio, result.sr, output_audio)
    png_path = render_diagnostic_sheet(plan, result, output_png)
    return audio_path, png_path, result

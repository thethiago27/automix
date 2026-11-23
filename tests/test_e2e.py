"""Teste ponta a ponta (E2E) com faixas musicais sintéticas reais e execução completa da CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from automix.analysis import analyze_track
from automix.cli import main as cli_main
from automix.dsp import measure_lufs, measure_true_peak_db
from automix.planner import AutoMixPlanner, PlanOptions
from automix.render import render_mix
from automix.reviewer import audit_mix_plan, audit_rendered_transition


def _synthesize_edm_track(
    path: Path,
    bpm: float,
    root_hz: float,
    duration_s: float = 20.0,
    sr: int = 44100,
) -> Path:
    """Sintetiza uma faixa eletrônica musical realista: kick 4/4, bassline, pad harmônico, hi-hats e drop."""
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float64) / sr
    beat_sec = 60.0 / bpm
    n_beats = int(duration_s / beat_sec)

    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(int(bpm * 100 + root_hz))

    # Acorde menor (root, minor 3rd, 5th) em oitava média (estéreo sutil)
    f1 = root_hz * 2.0
    f2 = f1 * (2.0 ** (3.0 / 12.0))
    f3 = f1 * (2.0 ** (7.0 / 12.0))
    pad_l = 0.14 * (
        np.sin(2 * np.pi * f1 * t) + 0.7 * np.sin(2 * np.pi * f2 * t) + 0.6 * np.sin(2 * np.pi * f3 * t)
    )
    pad_r = 0.14 * (
        np.sin(2 * np.pi * f1 * t + 0.2)
        + 0.7 * np.sin(2 * np.pi * (f2 * 1.002) * t)
        + 0.6 * np.sin(2 * np.pi * f3 * t)
    )

    # Envelope estrutural: intro -> build -> drop -> outro
    env = np.ones(n, dtype=np.float64)
    drop_t = duration_s * 0.35
    outro_t = duration_s * 0.75
    env[t < drop_t] = 0.55
    env[t > outro_t] = 0.55

    left += pad_l * env
    right += pad_r * env

    # Kick 4/4 + offbeat hi-hat + bassline sincrônica
    for b in range(n_beats):
        i0 = int(round(b * beat_sec * sr))
        if i0 >= n:
            break
        # Kick com pitch-drop (140 Hz -> 48 Hz)
        k_len = min(int(0.14 * sr), n - i0)
        kt = np.arange(k_len, dtype=np.float64) / sr
        f_inst = 48.0 + 95.0 * np.exp(-kt * 42.0)
        phase = 2.0 * np.pi * np.cumsum(f_inst) / sr
        kick = 0.55 * np.sin(phase) * np.exp(-kt * 18.0)
        gain_k = 1.0 if (drop_t <= b * beat_sec <= outro_t) else 0.75
        left[i0 : i0 + k_len] += kick * gain_k
        right[i0 : i0 + k_len] += kick * gain_k

        # Bassline no contratempo (sub-grave na tônica)
        b_i0 = int(round((b + 0.5) * beat_sec * sr))
        if b_i0 < n and drop_t <= b * beat_sec <= outro_t:
            blen = min(int(0.22 * sr), n - b_i0)
            bt = np.arange(blen, dtype=np.float64) / sr
            bass = 0.30 * np.sin(2.0 * np.pi * root_hz * bt) * np.exp(-bt * 6.0)
            left[b_i0 : b_i0 + blen] += bass
            right[b_i0 : b_i0 + blen] += bass

        # Hi-hat offbeat
        if b_i0 < n:
            hlen = min(int(0.05 * sr), n - b_i0)
            ht = np.arange(hlen, dtype=np.float64) / sr
            hat = 0.08 * rng.standard_normal(hlen) * np.exp(-ht * 55.0)
            left[b_i0 : b_i0 + hlen] += hat
            right[b_i0 : b_i0 + hlen] += hat * 0.9

    stereo = np.stack([left, right], axis=0).astype(np.float32)
    stereo = stereo / max(1.0, float(np.max(np.abs(stereo))) * 1.15)
    sf.write(str(path), stereo.T, sr, subtype="PCM_16")
    return path


def test_full_cli_pipeline_e2e(tmp_path: Path) -> None:
    music_dir = tmp_path / "musicas"
    music_dir.mkdir()

    # 3 músicas com BPMs e tons compatíveis (Am 8A -> Em 9A -> Bm 10A)
    t1 = _synthesize_edm_track(music_dir / "01_house_am.wav", bpm=122.0, root_hz=55.00, duration_s=18.0)   # A1 (Am)
    t2 = _synthesize_edm_track(music_dir / "02_techno_em.wav", bpm=125.0, root_hz=82.41, duration_s=18.0)  # E2 (Em)
    _synthesize_edm_track(music_dir / "03_peak_bm.wav", bpm=128.0, root_hz=61.74, duration_s=18.0)         # B1 (Bm)

    # 1. `automix analyze`
    assert cli_main(["analyze", str(t1), "--no-neural"]) == 0
    assert t1.with_suffix(".analysis.json").exists()

    # 2. `automix auto --render --preview`
    mix_yaml = tmp_path / "mix.yaml"
    mix_wav = tmp_path / "final_set.wav"
    rc = cli_main([
        "auto", str(music_dir),
        "-o", str(mix_yaml),
        "--beats", "8",
        "--ddsp-steps", "40",
        "--no-neural",
        "--render", str(mix_wav),
        "--preview",
    ])
    assert rc == 0
    assert mix_yaml.exists()
    assert mix_wav.exists()
    assert (tmp_path / "mix_preview.wav").exists()
    assert (tmp_path / "mix_preview.png").exists()

    # Audita qualidade do áudio final renderizado
    data, sr = sf.read(str(mix_wav), dtype="float32", always_2d=True)
    stereo = data.T
    assert sr == 44100
    assert stereo.shape[0] == 2
    assert stereo.shape[1] > sr * 25
    assert np.all(np.isfinite(stereo))
    lufs = measure_lufs(stereo, sr)
    tp = measure_true_peak_db(stereo, sr)
    assert -16.5 <= lufs <= -12.0, f"LUFS fora da faixa esperada: {lufs:.2f}"
    assert tp <= -0.95, f"True Peak acima do teto -1.0 dBTP: {tp:.2f}"

    # 3. `automix fx` em faixa individual
    fx_wav = tmp_path / "t2_repeat.wav"
    fx_args = ["fx", str(t2), "--effect", "beat_repeat", "--at", "8", "--beats", "4", "--no-neural", "-o", str(fx_wav)]
    assert cli_main(fx_args) == 0
    assert fx_wav.exists()

    # 4. `automix train` (self-supervised DDSP)
    model_pt = tmp_path / "policy.pt"
    assert cli_main([
        "train", str(music_dir), "-o", str(model_pt),
        "--epochs", "4", "--pairs", "16", "--batch-size", "8", "--device", "cpu", "--no-neural",
    ]) == 0
    assert model_pt.exists()


def test_club_festival_planner_render_and_post_render_audit_e2e(tmp_path: Path) -> None:
    music_dir = tmp_path / "club_set"
    music_dir.mkdir()
    paths = [
        _synthesize_edm_track(music_dir / "01_am.wav", bpm=122.0, root_hz=55.00, duration_s=24.0),
        _synthesize_edm_track(music_dir / "02_em.wav", bpm=124.0, root_hz=82.41, duration_s=24.0),
        _synthesize_edm_track(music_dir / "03_bm.wav", bpm=125.0, root_hz=61.74, duration_s=24.0),
    ]
    analyses = [analyze_track(p, prefer_neural_beats=False) for p in paths]
    plan = AutoMixPlanner(PlanOptions(mix_mode="club", creativity="festival", ddsp_steps=25)).plan(analyses)
    plan.validate()

    by_file = {a.file: a for a in analyses}
    ana_map = {e.id: by_file[e.file] for e in plan.tracks}
    aud = audit_mix_plan(plan, ana_map, base_dir=tmp_path)
    assert aud.overall_score >= 70.0
    assert aud.critical_count == 0

    rendered = render_mix(plan, base_dir=tmp_path)
    assert np.all(np.isfinite(rendered.audio))
    lufs = measure_lufs(rendered.audio, plan.master.sample_rate)
    tp = measure_true_peak_db(rendered.audio, plan.master.sample_rate)
    assert -16.5 <= lufs <= -12.0
    assert tp <= -0.95

    tr_aud = audit_rendered_transition(
        plan, 0, analyses=ana_map, base_dir=tmp_path,
    )
    assert np.isfinite(tr_aud.lufs_during)
    assert tr_aud.true_peak_db <= 0.5

"""Interface de linha de comando (`automix`) no estilo direto e legível do `reelbeat`.

Comandos:
- `automix analyze <faixas_ou_pasta>`: analisa BPM, Camelot, LUFS, drop, seções e salva `.analysis.json`
- `automix auto <faixas_ou_pasta>`: analisa, sequencia, otimiza com ML/DDSP (com `--review` opcional) e gera `mix.yaml`;
  com `--planner llm`, a IA escolhe a ordem, os pontos e os estilos e o motor executa
- `automix review <mix.yaml>`: revisa automaticamente o mix.yaml com Google Gemini (Antigravity SDK) e corrige problemas
- `automix render <mix.yaml>`: renderiza o set completo masterizado (WAV/FLAC/MP3)
- `automix preview <mix.yaml>`: gera áudio só das transições + painel espectral PNG
- `automix fx <musica>`: aplica efeito DJ sincronizado ao BPM em uma música
- `automix train <pasta>`: treina a rede neural `TransitionPolicyNet` via DDSP self-supervised
- `automix gui [musicas]`: abre a interface gráfica AutoMix Studio (janela desktop nativa ou navegador)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .analysis import ANALYSIS_BACKENDS, analyze_track, load_audio
from .domain import CREATIVITY_LEVELS, EFFECT_KINDS, MIX_MODES, EffectSpec
from .dsp import apply_track_effects, normalize_loudness, true_peak_limiter
from .io import load_mixplan, save_analysis, save_mixplan, sidecar_analysis_path
from .ml import append_reviewed_transitions, load_reviewed_transitions, train_policy_net
from .planner import AutoMixPlanner, PlanOptions
from .planner.auto import engine_style_for_window
from .render import analyze_or_load, render_mix, render_preview, save_audio
from .reviewer import (
    DEFAULT_REVIEW_MODEL,
    ComposeFailed,
    ComposeOptions,
    ReviewOptions,
    audit_mix_plan,
    compose_mix_plan,
    composed_transitions_for_training,
    load_plan_analyses,
    record_review_for_training,
    review_mix_plan,
    save_compose_failure_archive,
    save_gemini_key,
    save_review_archive,
)

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aiff", ".aif"}


def _collect_audio_files(inputs: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"caminho não encontrado: {p}")
        if p.is_dir():
            found = sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in AUDIO_EXTS)
            files.extend(found)
        elif p.suffix.lower() in AUDIO_EXTS:
            files.append(p)
        else:
            raise ValueError(f"formato de áudio não suportado: {p}")
    # Remove duplicados preservando ordem
    unique = list(dict.fromkeys(f.resolve() for f in files))
    if not unique:
        raise ValueError("nenhum arquivo de áudio encontrado nos caminhos informados")
    return unique


def cmd_analyze(args: argparse.Namespace) -> int:
    files = _collect_audio_files(args.inputs)
    for p in files:
        ana = analyze_track(
            p,
            duration=args.duration,
            prefer_neural_beats=not args.no_neural,
            use_stems=args.stems,
            analysis_backend=args.analysis_backend,
        )
        out = Path(args.output) if (args.output and len(files) == 1) else sidecar_analysis_path(p)
        save_analysis(ana, out, source=p)
        secs = ", ".join(f"{s.label}[{s.start_beat}-{s.end_beat}]" for s in ana.sections)
        print(
            f"{p.name}: {ana.bpm:.1f} BPM | {ana.key} (conf {ana.key_confidence:.2f}) | "
            f"{ana.lufs:.1f} LUFS | drop={ana.drop} | {len(ana.grid)} batidas | backend={ana.analysis_backend}"
        )
        print(f"  seções: {secs}")
        print(f"  cue_in={list(ana.cue_in_candidates[:3])} | cue_out={list(ana.cue_out_candidates[:3])} -> {out}")
    return 0


def cmd_auto(args: argparse.Namespace) -> int:
    files = _collect_audio_files(args.inputs)
    if len(files) < 2:
        raise ValueError("forneça pelo menos 2 músicas (ou uma pasta com 2+ músicas) para criar um automix")

    out_yaml = Path(args.output)
    analyses = []
    ana_paths: dict[str, str] = {}

    for idx, p in enumerate(files, 1):
        print(f"[{idx}/{len(files)}] Analisando {p.name}...")
        ana, jpath = analyze_or_load(
            p,
            cache_json=not args.reanalyze,
            prefer_neural_beats=not args.no_neural,
            use_stems=args.stems,
            analysis_backend=args.analysis_backend,
        )
        analyses.append(ana)
        ana_paths[ana.file] = str(jpath)

    use_llm = args.planner == "llm"
    if (args.review or use_llm) and args.save_review_api_key and args.review_api_key and args.review_api_key.strip():
        saved_key_path = save_gemini_key(args.review_api_key)
        print(f"Chave GEMINI_API_KEY salva em: {saved_key_path}")

    opts = PlanOptions(
        energy_arc=args.arc,
        mix_mode=args.mix_mode,
        creativity=args.creativity,
        target_lufs=args.lufs,
        transition_beats=args.beats,
        allow_pitch_shift=not args.no_pitch_shift,
        use_stems=args.stems,
        add_track_fx=not args.no_fx,
        allow_loops=not args.no_loops,
        allow_cuts=not args.no_cuts,
        allow_mashups=not args.no_mashups,
        ddsp_steps=args.ddsp_steps,
        model_path=args.model,
        base_dir=out_yaml.parent.resolve(),
    )
    composition: dict | None = None
    composer_summary: str | None = None
    if use_llm:
        print("A IA está montando o mix (ordem, pontos de entrada/saída e estilos) via Google Gemini...")
        try:
            comp = compose_mix_plan(
                analyses,
                options=ComposeOptions(
                    model_id=args.review_model,
                    api_key=args.review_api_key,
                    max_turns=args.compose_max_turns,
                    include_audio_listen=args.review_audio_listen,
                    user_instructions=args.review_instructions,
                ),
                plan_options=opts,
                progress=print,
                analysis_paths=ana_paths,
            )
        except ComposeFailed as exc:
            details = getattr(exc, "details", None)
            if isinstance(details, dict):
                saved = save_compose_failure_archive(details, out_yaml.parent.resolve() / "reviews")
                print(f"Composição da IA salva em: {saved}", file=sys.stderr)
            raise
        plan = comp.plan
        composition = comp.to_dict(include_transcript=True)
        composer_summary = comp.summary
    else:
        print("Planejando setlist e otimizando transições (ML/DDSP)...")
        plan = AutoMixPlanner(opts).plan(analyses, analysis_paths=ana_paths)
    save_mixplan(plan, out_yaml)
    print(f"Roteiro salvo em: {out_yaml}")
    for note in plan.notes:
        print(f"  • {note}")

    if args.review or use_llm:
        if use_llm:
            print("\nAjuste final do mix composto pela IA (revisão LLM, sem reordenar)...")
        else:
            print("\nIniciando revisão automática com Google Gemini (Antigravity SDK)...")
        analyses_by_file = {a.file: a for a in analyses}
        rev_opts = ReviewOptions(
            model_id=args.review_model,
            api_key=args.review_api_key,
            max_turns=args.review_max_turns,
            ddsp_steps=args.ddsp_steps,
            # O mix da IA não é reordenado: `reorder_setlist` refaria os pares pela regra
            allow_reorder=not args.no_review_reorder and not use_llm,
            allow_audio_audit=args.review_audio_audit,
            include_diagnostic_image=args.review_diagnostic_image,
            include_transition_audio=args.review_audio_listen,
            user_instructions=args.review_instructions,
            base_dir=out_yaml.parent.resolve(),
            plan_origin="llm" if use_llm else "engine",
            composer_summary=composer_summary,
        )
        rev = review_mix_plan(plan, analyses_by_file, options=rev_opts, progress=print)
        plan = rev.plan
        reviews_dir = out_yaml.parent.resolve() / "reviews"
        try:
            json_out, md_out = save_review_archive(
                rev, reviews_dir, extra_meta={
                    "plan_path": str(out_yaml.resolve()),
                    **({"composition": composition} if composition is not None else {}),
                },
            )
        except Exception as exc:
            json_out, md_out = None, None
            print(f"Aviso: falha ao salvar output completo da revisão: {exc}", file=sys.stderr)
        save_mixplan(plan, out_yaml)
        _print_review_summary(rev)
        if json_out and md_out:
            print(f"Output completo do LLM salvo em: {json_out} (Markdown: {md_out})")
        print(f"Roteiro revisado salvo em: {out_yaml}")
        if use_llm:
            _save_compose_training_examples(rev, args.training_data, out_yaml.parent.resolve(), analyses, opts)
        else:
            _save_training_examples(rev, args.training_data, out_yaml.parent.resolve())

    if args.render:
        out_audio = Path(args.render) if isinstance(args.render, str) else out_yaml.with_suffix(".wav")
        res = render_mix(plan, base_dir=out_yaml.parent.resolve(), progress=print)
        save_audio(res.audio, res.sr, out_audio)
        print(
            f"Mix renderizado: {out_audio} "
            f"({res.duration_seconds:.1f}s | {res.lufs:.1f} LUFS | {res.true_peak_db:.1f} dBTP)"
        )

    if args.preview:
        prev_wav = out_yaml.with_name(f"{out_yaml.stem}_preview.wav")
        prev_png = out_yaml.with_name(f"{out_yaml.stem}_preview.png")
        a_out, p_out, _ = render_preview(
            plan, base_dir=out_yaml.parent.resolve(), output_audio=prev_wav, output_png=prev_png,
        )
        print(f"Prévia das transições: {a_out} | Diagnóstico visual: {p_out}")

    return 0


def _print_review_summary(rev) -> None:
    print(
        f"\n=== Relatório LLM Review ({rev.model_id}) ===\n"
        f"Veredito: {rev.verdict.upper()} | Score: {rev.score_before:.1f} → {rev.score_after:.1f}/100 "
        f"({rev.score_delta:+.1f}) | Turnos: {rev.turns_used}"
    )
    print(f"Resumo: {rev.summary}")
    if rev.changes:
        print(f"Correções aplicadas ({len(rev.changes)}):")
        for ch in rev.changes:
            print(f"  {ch.step}. [{ch.target}] {ch.summary} ({ch.score_before:.1f}→{ch.score_after:.1f}) — {ch.reason}")
    if rev.remaining_recommendations:
        print("Recomendações opcionais:")
        for rec in rev.remaining_recommendations:
            print(f"  • {rec}")
    if rev.usage.get("total_tokens"):
        print(
            f"Tokens Gemini: {rev.usage['input_tokens']} in / "
            f"{rev.usage['output_tokens']} out ({rev.usage['total_tokens']} total)"
        )


def _save_training_examples(rev, dataset: str | None, base_dir: Path) -> None:
    if not dataset:
        return
    saved = record_review_for_training(rev, dataset, base_dir=base_dir)
    print(f"{len(saved)} transição(ões) aprovada(s) guardada(s) para treinar o modelo em: {dataset}")


def _save_compose_training_examples(rev, dataset: str | None, base_dir: Path, analyses, opts: PlanOptions) -> None:
    """Modo `--planner llm`: a escolha final da IA × o que o motor escolheria na mesma janela."""
    if not dataset:
        return
    by_path = {str(Path(a.file).resolve()): a for a in analyses}

    def _engine_style(ea, eb, tr):
        a = by_path.get(str((base_dir / ea.file).resolve()))
        b = by_path.get(str((base_dir / eb.file).resolve()))
        if a is None or b is None:
            return None
        return engine_style_for_window(
            a, b, ea.cue_out, eb.cue_in, tr.beats, options=opts,
            shift_a=ea.pitch_shift_semitones, shift_b=eb.pitch_shift_semitones,
        )

    saved = composed_transitions_for_training(rev, engine_style=_engine_style, base_dir=base_dir)
    append_reviewed_transitions(dataset, saved)
    print(f"{len(saved)} transição(ões) do mix da IA guardada(s) para o modelo aprender em: {dataset}")


def cmd_review(args: argparse.Namespace) -> int:
    plan_path = Path(args.plan)
    plan = load_mixplan(plan_path)
    base_dir = plan_path.parent.resolve()
    analyses = load_plan_analyses(plan, base_dir=base_dir, prefer_neural_beats=not args.no_neural)

    if args.audit_only:
        audit = audit_mix_plan(plan, analyses, base_dir=base_dir)
        print(
            f"Auditoria determinística ({plan_path.name}): score {audit.overall_score:.1f}/100 | "
            f"{audit.critical_count} críticos, {audit.warning_count} avisos, {audit.info_count} infos"
        )
        for iss in audit.issues:
            print(f"  [{iss.severity.upper()}] ({iss.target}) {iss.code}: {iss.message}")
            if iss.suggestion:
                print(f"     → {iss.suggestion}")
        if args.json_report:
            Path(args.json_report).write_text(
                json.dumps(audit.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8",
            )
            print(f"Relatório JSON salvo em: {args.json_report}")
        return 0

    if args.save_api_key and args.api_key and args.api_key.strip():
        saved_key_path = save_gemini_key(args.api_key)
        print(f"Chave GEMINI_API_KEY salva em: {saved_key_path}")

    opts = ReviewOptions(
        model_id=args.model,
        api_key=args.api_key,
        max_turns=args.max_turns,
        ddsp_steps=args.ddsp_steps,
        allow_reorder=not args.no_reorder,
        allow_audio_audit=not args.no_audio_audit,
        include_diagnostic_image=args.diagnostic_image,
        include_transition_audio=args.audio_listen,
        user_instructions=args.instructions,
        base_dir=base_dir,
    )
    rev = review_mix_plan(plan, analyses, options=opts, progress=print)
    out_yaml = Path(args.output) if args.output else plan_path
    reviews_dir = out_yaml.parent.resolve() / "reviews"
    try:
        json_out, md_out = save_review_archive(
            rev, reviews_dir, extra_meta={"plan_path": str(out_yaml.resolve())},
        )
    except Exception as exc:
        json_out, md_out = None, None
        print(f"Aviso: falha ao salvar output completo da revisão: {exc}", file=sys.stderr)
    _print_review_summary(rev)
    if json_out and md_out:
        print(f"Output completo do LLM salvo em: {json_out} (Markdown: {md_out})")

    save_mixplan(rev.plan, out_yaml)
    print(f"Roteiro revisado salvo em: {out_yaml}")
    _save_training_examples(rev, args.training_data, base_dir)

    if args.json_report:
        Path(args.json_report).write_text(
            json.dumps(rev.to_dict(include_transcript=True), ensure_ascii=False, indent=2), encoding="utf-8",
        )
        print(f"Relatório JSON salvo em: {args.json_report}")

    if args.render:
        out_audio = Path(args.render) if isinstance(args.render, str) else out_yaml.with_suffix(".wav")
        res = render_mix(rev.plan, base_dir=out_yaml.parent.resolve(), progress=print)
        save_audio(res.audio, res.sr, out_audio)
        print(
            f"Mix renderizado: {out_audio} "
            f"({res.duration_seconds:.1f}s | {res.lufs:.1f} LUFS | {res.true_peak_db:.1f} dBTP)"
        )

    if args.preview:
        prev_wav = out_yaml.with_name(f"{out_yaml.stem}_preview.wav")
        prev_png = out_yaml.with_name(f"{out_yaml.stem}_preview.png")
        a_out, p_out, _ = render_preview(
            rev.plan, base_dir=out_yaml.parent.resolve(), output_audio=prev_wav, output_png=prev_png,
        )
        print(f"Prévia das transições: {a_out} | Diagnóstico visual: {p_out}")

    return 0


def cmd_render(args: argparse.Namespace) -> int:
    plan_path = Path(args.plan)
    plan = load_mixplan(plan_path)
    out_audio = Path(args.output) if args.output else plan_path.with_suffix(".wav")
    res = render_mix(plan, base_dir=plan_path.parent.resolve(), progress=print)
    save_audio(res.audio, res.sr, out_audio)
    print(
        f"Mix salvo em {out_audio} ({res.duration_seconds:.1f}s | "
        f"{res.lufs:.1f} LUFS | True Peak {res.true_peak_db:.1f} dBTP)"
    )
    return 0


def cmd_preview(args: argparse.Namespace) -> int:
    plan_path = Path(args.plan)
    plan = load_mixplan(plan_path)
    out_audio = Path(args.audio) if args.audio else plan_path.with_name(f"{plan_path.stem}_preview.wav")
    out_png = Path(args.image) if args.image else plan_path.with_name(f"{plan_path.stem}_preview.png")
    a_out, p_out, res = render_preview(
        plan,
        base_dir=plan_path.parent.resolve(),
        output_audio=out_audio,
        output_png=out_png,
        margin_seconds=args.margin,
    )
    print(f"Prévia salva em: {a_out} | Painel diagnóstico: {p_out} ({len(res.transitions)} transições)")
    return 0


def cmd_fx(args: argparse.Namespace) -> int:
    src = Path(args.audio)
    ana, _ = analyze_or_load(
        src,
        cache_json=True,
        prefer_neural_beats=not args.no_neural,
        analysis_backend=args.analysis_backend,
    )
    audio, sr = load_audio(src, sr=44100)

    default_at = float(ana.drop - args.beats) if (ana.drop and ana.drop >= args.beats) else 16.0
    at_beat = float(args.at) if args.at is not None else default_at
    params: dict = {}
    if args.effect == "filter_sweep":
        params = {"mode": args.mode, "start_hz": args.start_hz, "end_hz": args.end_hz, "q": args.q}
    elif args.effect == "echo_out":
        params = {"subdivision": args.subdivision, "feedback": args.feedback, "tail_beats": 4.0}
    elif args.effect == "beat_repeat":
        params = {"divisions": [0.5, 0.25, 0.125], "hpf_start_hz": 160.0, "hpf_end_hz": 2600.0}
    elif args.effect == "reverb_wash":
        params = {"room_size": 0.85, "wet_start": 0.05, "wet_end": 0.80}
    elif args.effect == "vinyl_brake":
        params = {"curve_power": 2.2}
    elif args.effect == "flanger":
        params = {"period_beats": 4.0, "feedback": 0.45, "mix": 0.55}
    elif args.effect == "eq_kill":
        params = {"band": args.band, "gain": 0.0}
    elif args.effect == "backspin":
        params = {"speed_end": 5.5, "curve_power": 2.2}
    elif args.effect == "trans_gate":
        params = {"subdivision": 0.25, "duty": 0.45, "depth": 0.90}
    elif args.effect == "phaser":
        params = {"period_beats": 8.0, "feedback": 0.45, "mix": 0.55}
    elif args.effect == "noise_riser":
        params = {"mode": "up", "start_hz": 280.0, "end_hz": 8200.0, "q": 2.6, "level": 0.28}
    elif args.effect == "spiral_echo":
        params = {"subdivision": args.subdivision, "feedback": args.feedback, "pitch_ratio": 1.06, "tail_beats": 2.0}
    elif args.effect == "bitcrush":
        params = {"bits": 6.0, "downsample": 6, "mix": 0.75, "ramp": True}
    elif args.effect == "slip_roll":
        params = {"loop_beats": 0.5, "hpf_start_hz": 120.0, "hpf_end_hz": 1800.0}
    elif args.effect == "sub_drop":
        params = {"start_hz": 92.0, "end_hz": 34.0, "level": 0.42, "decay_beats": 2.5}

    spec = EffectSpec(kind=args.effect, at_beat=at_beat, duration_beats=float(args.beats), params=params)
    processed = apply_track_effects(audio, sr, ana.grid, (spec,))
    processed, _ = normalize_loudness(processed, sr, target_lufs=args.lufs)
    processed = true_peak_limiter(processed, sr, ceiling_db=-1.0)

    out = Path(args.output) if args.output else src.with_name(f"{src.stem}_{args.effect}.wav")
    save_audio(processed, sr, out)
    print(
        f"Efeito {args.effect!r} aplicado em [{at_beat:.1f}..{at_beat + args.beats:.1f}] "
        f"batidas ({ana.bpm:.1f} BPM) -> {out}"
    )
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    files = _collect_audio_files(args.inputs)
    analyses = []
    for idx, p in enumerate(files, 1):
        print(f"[{idx}/{len(files)}] Carregando análise de {p.name}...")
        ana, _ = analyze_or_load(
            p,
            cache_json=True,
            prefer_neural_beats=not args.no_neural,
            analysis_backend=args.analysis_backend,
        )
        analyses.append(ana)

    reviewed = load_reviewed_transitions(args.training_data) if args.training_data else []
    print(
        f"Treinando TransitionPolicyNet via DDSP ({args.epochs} épocas, {args.pairs} pares"
        f" + {len(reviewed)} transições revisadas pela IA)..."
    )
    _, report = train_policy_net(
        analyses,
        output_path=args.output,
        epochs=args.epochs,
        n_pairs=args.pairs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        reviewed_examples=reviewed,
        include_flag_forced=args.include_flag_forced,
    )
    chosen = (
        f"{report.epochs} de {report.max_epochs} épocas (escolhidas por {report.epoch_selection})"
        if report.epoch_selection != "none"
        else f"{report.epochs} épocas"
    )
    val_txt = (
        ""
        if report.val_style_accuracy is None
        else f" | imitação da regra em pares fora do treino: {report.val_style_accuracy * 100:.1f}%"
    )
    print(
        f"Treino concluído! {chosen} | Loss: {report.initial_loss:.4f} -> {report.final_loss:.4f} | "
        f"Acurácia de estilo (treino): {report.style_accuracy * 100:.1f}%{val_txt} | "
        f"Modelo salvo em: {report.checkpoint_path}"
    )
    if report.reviewed_examples or report.reviewed_skipped or report.reviewed_forced:
        print(
            f"Transições revisadas: {report.reviewed_examples} usadas "
            f"({report.reviewed_style_changed} com estilo mudado pela IA: {report.reviewed_free} livres, "
            f"{report.reviewed_unknown} de origem desconhecida), {report.reviewed_forced} forçadas por bandeira "
            f"({report.reviewed_forced_excluded} fora do treino), {report.reviewed_skipped} descartadas."
        )
    if report.reviewed_val_net_agreement is not None and report.reviewed_val_rule_agreement is not None:
        net_lo, net_hi = report.reviewed_val_net_ci or (0.0, 1.0)
        rule_lo, rule_hi = report.reviewed_val_rule_ci or (0.0, 1.0)
        print(
            f"Acordo com a revisão em {report.reviewed_val_examples} transições de "
            f"{report.reviewed_val_pairs} pares de músicas fora do treino ({report.reviewed_val_scheme}): "
            f"rede {report.reviewed_val_net_agreement * 100:.1f}% (IC 95% {net_lo * 100:.0f}–{net_hi * 100:.0f}%) | "
            f"regra fixa {report.reviewed_val_rule_agreement * 100:.1f}% "
            f"(IC 95% {rule_lo * 100:.0f}–{rule_hi * 100:.0f}%) | só a rede acerta: {report.reviewed_val_net_only}, "
            f"só a regra: {report.reviewed_val_rule_only}"
        )
    for note in report.notes:
        print(f"  • {note}")
    return 0


def cmd_gui(args: argparse.Namespace) -> int:
    try:
        from .gui import launch_gui
    except ImportError as exc:
        raise RuntimeError(
            "Dependências da GUI não instaladas. Execute: uv pip install -e '.[gui]'"
        ) from exc

    return launch_gui(
        host=args.host,
        port=args.port,
        browser=args.browser,
        debug=args.debug,
        workspace=args.workspace,
        project=args.project,
        plan_path=args.plan,
        inputs=args.inputs or None,
        no_open=args.no_open,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="automix",
        description="AutoMix DJ automático com DSP, matemática musical e Machine Learning (DDSP).",
    )
    p.add_argument("--version", action="version", version=f"automix {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    # analyze
    a = sub.add_parser("analyze", help="analisa BPM, tonalidade Camelot, LUFS, drop, seções e cue points")
    a.add_argument("inputs", nargs="+", help="arquivos ou pastas de música")
    a.add_argument("-o", "--output", help="caminho do JSON (apenas quando há 1 arquivo)")
    a.add_argument("--duration", type=float, help="analisa apenas os primeiros N segundos")
    a.add_argument("--stems", action="store_true", help="usa separação de stems para atividade vocal exata")
    a.add_argument(
        "--analysis-backend",
        default="auto",
        choices=list(ANALYSIS_BACKENDS),
        help="backend de análise: auto (Apple MusicUnderstanding -> beat_this -> librosa), apple, neural ou librosa",
    )
    a.add_argument(
        "--no-neural",
        action="store_true",
        help="desativa beat_this (com --analysis-backend auto, pula beat_this mantendo compatibilidade)",
    )
    a.set_defaults(func=cmd_analyze)

    # auto
    au = sub.add_parser("auto", help="cria automaticamente o roteiro mix.yaml com ML/DDSP (e opcionalmente renderiza)")
    au.add_argument("inputs", nargs="+", help="arquivos ou pasta de músicas")
    au.add_argument("-o", "--output", default="mix.yaml", help="arquivo YAML do roteiro (padrão: mix.yaml)")
    au.add_argument("--arc", default="warmup_peak_cooldown",
                    choices=["warmup_peak_cooldown", "ascending", "club_peak", "chill", "keep_order"],
                    help="curva de energia do set")
    au.add_argument("--mix-mode", default="club", choices=list(MIX_MODES),
                    help="seleção de trechos: full, club (padrão), quick_mix ou festival")
    au.add_argument("--creativity", default="club", choices=list(CREATIVITY_LEVELS),
                    help="nível de criatividade DJ (FX/loops/cortes): subtle, club (padrão) ou festival")
    au.add_argument("--beats", type=int, help="força duração fixa de transição em batidas (ex.: 16 ou 32)")
    au.add_argument("--lufs", type=float, default=-14.0, help="loudness alvo EBU R128 em LUFS (padrão: -14.0)")
    au.add_argument("--ddsp-steps", type=int, default=120, help="iterações do otimizador DDSP por transição")
    au.add_argument("--model", help="checkpoint .pt treinado da TransitionPolicyNet (opcional)")
    au.add_argument("--stems", action="store_true", help="habilita separação de stems nas transições")
    au.add_argument("--no-pitch-shift", action="store_true", help="desativa pitch-shift harmônico ±1 semitom")
    au.add_argument("--no-fx", action="store_true", help="não agenda efeitos DJ solo")
    au.add_argument("--no-loops", action="store_true", help="desativa loops automáticos (Loop-Out / Loop-In / solo)")
    au.add_argument("--no-cuts", action="store_true", help="desativa cortes internos em trechos parados")
    au.add_argument("--no-mashups", action="store_true", help="desativa mashups automáticos por stems nas transições")
    au.add_argument(
        "--analysis-backend",
        default="auto",
        choices=list(ANALYSIS_BACKENDS),
        help="backend de análise: auto (Apple MusicUnderstanding -> beat_this -> librosa), apple, neural ou librosa",
    )
    au.add_argument(
        "--no-neural",
        action="store_true",
        help="desativa beat_this (com --analysis-backend auto, pula beat_this mantendo compatibilidade)",
    )
    au.add_argument("--reanalyze", action="store_true", help="ignora .analysis.json em cache")
    au.add_argument(
        "--planner",
        default="engine",
        choices=["engine", "llm"],
        help=(
            "quem monta o mix: engine (motor AutoMix, padrão) ou llm (a IA escolhe ordem, pontos, durações e "
            "estilos via Google Gemini / Antigravity SDK, o motor executa e a revisão faz o ajuste final; "
            "usa --review-*)"
        ),
    )
    au.add_argument("--compose-max-turns", type=int, default=8,
                    help="máximo de turnos da IA para compor o mix com --planner llm")
    au.add_argument(
        "--review",
        action="store_true",
        help="executa revisão e correção automática com Google Gemini (Antigravity SDK) antes de renderizar",
    )
    au.add_argument("--review-model", default=None,
                    help=f"modelo Google Gemini no Antigravity SDK (padrão: {DEFAULT_REVIEW_MODEL})")
    au.add_argument("--review-api-key", default=None,
                    help="chave GEMINI_API_KEY (opcional; usa chave salva ou variável de ambiente)")
    au.add_argument("--save-review-api-key", action="store_true",
                    help="salva a chave informada em --review-api-key localmente (~/.automix/secrets.json)")
    au.add_argument("--review-instructions", default=None,
                    help="instruções criativas extras para o revisor LLM (ex.: 'viradas curtas de club')")
    au.add_argument("--review-max-turns", type=int, default=10, help="máximo de turnos agênticos da revisão LLM")
    au.add_argument("--review-audio-audit", action="store_true",
                    help="permite ao LLM renderizar transições para auditar fisicamente o áudio DSP")
    au.add_argument("--review-diagnostic-image", action="store_true",
                    help="anexa folha diagnóstica espectral PNG para revisão multimodal")
    au.add_argument(
        "--review-audio-listen",
        action="store_true",
        help="envia áudio real (prévias na composição --planner llm e viradas na revisão) para o Gemini ouvir",
    )
    au.add_argument("--no-review-reorder", action="store_true", help="impede o LLM de reordenar o setlist")
    au.add_argument("--training-data", metavar="ARQUIVO",
                    help="guarda as transições aprovadas pela revisão neste .jsonl para treinar o modelo")
    au.add_argument("--render", nargs="?", const=True, help="já renderiza o mix (opcional: caminho do arquivo)")
    au.add_argument("--preview", action="store_true", help="gera também prévia das transições + gráfico PNG")
    au.set_defaults(func=cmd_auto)

    # review
    rv = sub.add_parser(
        "review",
        help="revisa automaticamente um mix.yaml com Google Gemini (Antigravity SDK) e corrige problemas",
    )
    rv.add_argument("plan", help="arquivo mix.yaml gerado pelo motor")
    rv.add_argument("-o", "--output", help="caminho de saída do YAML corrigido (padrão: sobrescreve o original)")
    rv.add_argument(
        "--model",
        default=None,
        help=f"modelo Google Gemini no Antigravity SDK (padrão: {DEFAULT_REVIEW_MODEL})",
    )
    rv.add_argument("--api-key", default=None, help="chave GEMINI_API_KEY (padrão: salva ou env)")
    rv.add_argument(
        "--save-api-key",
        action="store_true",
        help="salva a chave informada em --api-key localmente (~/.automix/secrets.json)",
    )
    rv.add_argument("--instructions", default=None, help="instruções criativas opcionais para a revisão")
    rv.add_argument("--max-turns", type=int, default=10, help="limite de turnos do agente revisor")
    rv.add_argument("--ddsp-steps", type=int, default=120, help="iterações DDSP ao re-otimizar transições")
    rv.add_argument("--no-reorder", action="store_true", help="não permite reordenar faixas do setlist")
    rv.add_argument(
        "--no-audio-audit", action="store_true", help="desativa ferramenta de auditoria física de áudio DSP",
    )
    rv.add_argument(
        "--diagnostic-image", action="store_true", help="envia PNG espectral das viradas ao modelo (multimodal)",
    )
    rv.add_argument(
        "--audio-listen", action="store_true",
        help="envia o áudio real renderizado das transições para o Gemini ouvir (multimodal)",
    )
    rv.add_argument(
        "--audit-only", action="store_true", help="executa apenas a auditoria objetiva local sem chamar LLM",
    )
    rv.add_argument("--json-report", help="salva relatório detalhado da auditoria/revisão em JSON")
    rv.add_argument("--training-data", metavar="ARQUIVO",
                    help="guarda as transições aprovadas pela revisão neste .jsonl para treinar o modelo")
    rv.add_argument("--no-neural", action="store_true", help="usa librosa se precisar analisar faixas sem cache")
    rv.add_argument("--render", nargs="?", const=True, help="renderiza o set após revisar (opcional: caminho de saída)")
    rv.add_argument("--preview", action="store_true", help="gera prévia das viradas + PNG após revisar")
    rv.set_defaults(func=cmd_review)

    # render
    r = sub.add_parser("render", help="renderiza o áudio final masterizado a partir de um mix.yaml")
    r.add_argument("plan", help="arquivo mix.yaml")
    r.add_argument("-o", "--output", help="arquivo de saída (.wav, .flac, .mp3)")
    r.set_defaults(func=cmd_render)

    # preview
    pv = sub.add_parser("preview", help="gera áudio só das transições + painel espectral PNG")
    pv.add_argument("plan", help="arquivo mix.yaml")
    pv.add_argument("--audio", help="áudio de saída da prévia")
    pv.add_argument("--image", help="PNG de saída do diagnóstico espectral")
    pv.add_argument("--margin", type=float, default=4.0, help="segundos antes/depois de cada virada")
    pv.set_defaults(func=cmd_preview)

    # fx
    fx = sub.add_parser("fx", help="aplica efeito DJ sincronizado ao BPM em uma música")
    fx.add_argument("audio", help="arquivo de música")
    fx.add_argument("--effect", required=True, choices=list(EFFECT_KINDS), help="tipo de efeito DJ")
    fx.add_argument("--at", type=float, help="batida de início (padrão: imediatamente antes do drop)")
    fx.add_argument("--beats", type=float, default=8.0, help="duração em batidas (padrão: 8)")
    fx.add_argument("--mode", default="hp", choices=["hp", "lp", "color"], help="modo para filter_sweep")
    fx.add_argument("--start-hz", type=float, default=80.0)
    fx.add_argument("--end-hz", type=float, default=4200.0)
    fx.add_argument("--q", type=float, default=1.4)
    fx.add_argument("--subdivision", type=float, default=0.75, help="subdivisão de batida para echo_out")
    fx.add_argument("--feedback", type=float, default=0.55, help="feedback para echo_out")
    fx.add_argument("--band", default="low", choices=["low", "mid", "high"], help="banda para eq_kill")
    fx.add_argument("--lufs", type=float, default=-14.0)
    fx.add_argument(
        "--analysis-backend",
        default="auto",
        choices=list(ANALYSIS_BACKENDS),
        help="backend de análise: auto (Apple MusicUnderstanding -> beat_this -> librosa), apple, neural ou librosa",
    )
    fx.add_argument(
        "--no-neural",
        action="store_true",
        help="desativa beat_this (com --analysis-backend auto, pula beat_this mantendo compatibilidade)",
    )
    fx.add_argument("-o", "--output", help="arquivo de saída")
    fx.set_defaults(func=cmd_fx)

    # train
    tr = sub.add_parser("train", help="treina a rede neural TransitionPolicyNet via DDSP na sua biblioteca")
    tr.add_argument("inputs", nargs="+", help="arquivos ou pasta de músicas")
    tr.add_argument("-o", "--output", default="automix_policy.pt", help="arquivo .pt de saída")
    tr.add_argument("--epochs", type=int, default=30)
    tr.add_argument("--pairs", type=int, default=256, help="pares sintéticos de transição amostrados")
    tr.add_argument("--batch-size", type=int, default=32)
    tr.add_argument("--lr", type=float, default=2e-3)
    tr.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    tr.add_argument("--training-data", metavar="ARQUIVO",
                    help="usa as transições revisadas pela IA guardadas neste .jsonl como exemplos extras")
    tr.add_argument("--include-flag-forced", action="store_true",
                    help="usa também as trocas de estilo forçadas por bandeira da auditoria (fora por padrão)")
    tr.add_argument(
        "--analysis-backend",
        default="auto",
        choices=list(ANALYSIS_BACKENDS),
        help="backend de análise: auto (Apple MusicUnderstanding -> beat_this -> librosa), apple, neural ou librosa",
    )
    tr.add_argument(
        "--no-neural",
        action="store_true",
        help="desativa beat_this (com --analysis-backend auto, pula beat_this mantendo compatibilidade)",
    )
    tr.set_defaults(func=cmd_train)

    # gui
    g = sub.add_parser("gui", help="abre o AutoMix Studio GUI (janela desktop nativa ou navegador)")
    g.add_argument("inputs", nargs="*", help="pasta de projeto ou arquivos/pastas de música para carregar ao iniciar")
    g.add_argument("--project", help="nome ou pasta do projeto AutoMix para abrir (ou criar)")
    g.add_argument("--plan", help="arquivo mix.yaml para abrir inicialmente")
    g.add_argument("--browser", action="store_true", help="abre no navegador em vez da janela desktop nativa")
    g.add_argument("--host", default="127.0.0.1")
    g.add_argument("--port", type=int, default=0, help="porta HTTP local (0 = automática)")
    g.add_argument("--workspace", help="diretório raiz do estúdio (projetos, modelos e cache)")
    g.add_argument("--debug", action="store_true", help="ativa logs detalhados e DevTools")
    g.add_argument("--no-open", action="store_true", help="não abre aba do navegador (com --browser)")
    g.set_defaults(func=cmd_gui)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

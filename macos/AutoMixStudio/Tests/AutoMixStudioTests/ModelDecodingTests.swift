import XCTest
@testable import AutoMixCore

final class ModelDecodingTests: XCTestCase {
    private let decoder = JSONDecoder()

    func testDecodeHealthInfo() throws {
        let json = """
        {
          "status": "ok",
          "version": "0.9.4",
          "device": "mps",
          "studio_root": "/Users/test/AutoMixProjects",
          "workspace": "/Users/test/AutoMixProjects/demo-set",
          "active_project_id": "proj-1",
          "has_ffmpeg": true,
          "styles": [
            "bass_swap", "eq_blend", "filter_sweep", "echo_out", "stem_vocal_bridge",
            "drop_swap", "vinyl_brake_cut", "loop_out_blend", "backspin_cut", "riser_drop_swap",
            "crossfade"
          ],
          "effects": [
            "filter_sweep", "echo_out", "reverb_wash", "beat_repeat", "vinyl_brake",
            "flanger", "eq_kill", "backspin", "trans_gate", "phaser",
            "noise_riser", "spiral_echo", "bitcrush", "slip_roll", "sub_drop"
          ],
          "mix_modes": ["full", "club", "quick_mix", "festival"],
          "creativity_levels": ["subtle", "club", "festival"],
          "llm_review": {
            "available": true,
            "provider": "google-antigravity",
            "configured": true,
            "env_var": "GEMINI_API_KEY",
            "key_source": "saved",
            "key_hint": "AIza...9x2a",
            "has_saved_key": true,
            "default_model": "gemini-4-hydrogen",
            "suggested_models": [
              {"id": "gemini-4-hydrogen", "label": "Gemini 4 Hydrogen", "note": "Equilibrado"},
              {"id": "gemini-4-neon", "label": "Gemini 4 Neon", "note": "Raciocínio multimodal"}
            ]
          }
        }
        """
        let health = try decoder.decode(HealthInfo.self, from: Data(json.utf8))
        XCTAssertEqual(health.status, "ok")
        XCTAssertEqual(health.version, "0.9.4")
        XCTAssertEqual(health.device, "mps")
        XCTAssertEqual(health.activeProjectId, "proj-1")
        XCTAssertTrue(health.hasFfmpeg)
        XCTAssertEqual(health.styles.count, 11)
        XCTAssertTrue(health.styles.contains(.crossfade))
        XCTAssertEqual(health.effects.count, 15)
        XCTAssertEqual(health.mixModes, [.full, .club, .quick_mix, .festival])
        XCTAssertEqual(health.creativityLevels, [.subtle, .club, .festival])
        XCTAssertEqual(health.llmReview?.available, true)
        XCTAssertEqual(health.llmReview?.keySource, .saved)
        XCTAssertEqual(health.llmReview?.keyHint, "AIza...9x2a")
        XCTAssertEqual(health.llmReview?.hasSavedKey, true)
        XCTAssertEqual(health.llmReview?.suggestedModels.count, 2)
    }

    func testDecodeMixPlanDataWithCueBoundsAndHistory() throws {
        let json = """
        {
          "version": 7,
          "etag": "v7-abc123",
          "plan_path": "/tmp/project/mix.yaml",
          "master": {
            "sample_rate": 44100,
            "target_lufs": -13.5,
            "true_peak_db": -1.0,
            "energy_arc": "club_peak",
            "mix_mode": "festival",
            "creativity": "festival",
            "crossover_low_hz": 250.0,
            "crossover_high_hz": 2500.0
          },
          "tracks": [
            {
              "index": 0,
              "id": "trk_a",
              "track_id": "trk_a",
              "name": "Sunrise Anthem",
              "filename": "sunrise.wav",
              "file": "tracks/sunrise.wav",
              "resolved_path": "/tmp/project/tracks/sunrise.wav",
              "audio_url": "/api/audio/track/trk_a",
              "bpm": 126.0,
              "key": "8A",
              "lufs": -9.4,
              "cue_in": 16,
              "cue_out": 496,
              "cue_in_sec": 7.619,
              "cue_out_sec": 236.19,
              "duration_sec": 252.0,
              "playable_sec": 228.571,
              "total_beats": 528,
              "pitch_shift_semitones": 0,
              "gain_db": -0.5,
              "fx": [
                {"kind": "noise_riser", "at_beat": 124.0, "duration_beats": 4.0, "params": {"mode": "up", "level": 0.28}}
              ],
              "loops": [
                {"at_beat": 64.0, "length_beats": 8.0, "repeats": 2, "mode": "ramp_hpf", "role": "buildup_roll"}
              ],
              "cuts": [
                {"start_beat": 256, "end_beat": 288, "reason": "breakdown longo"}
              ],
              "sections": [
                {"start_beat": 0, "end_beat": 64, "label": "intro", "energy": 0.35},
                {"start_beat": 128, "end_beat": 256, "label": "drop", "energy": 0.96}
              ],
              "loop_candidates": [
                {"start_beat": 32, "length_beats": 8, "kind": "instrumental_groove", "score": 0.91, "vocal_mean": 0.08, "energy": 0.62}
              ],
              "highlights": [
                {"start_beat": 112, "end_beat": 144, "label": "buildup_to_drop", "score": 0.94, "energy": 0.89}
              ],
              "drop": 128,
              "drops": [128, 320],
              "mean_energy": 0.78
            },
            {
              "index": 1,
              "id": "trk_b",
              "track_id": "trk_b",
              "name": "Midnight Drive",
              "filename": "midnight.wav",
              "file": "tracks/midnight.wav",
              "resolved_path": "/tmp/project/tracks/midnight.wav",
              "audio_url": "/api/audio/track/trk_b",
              "bpm": 128.0,
              "key": "9A",
              "lufs": -8.9,
              "cue_in": 32,
              "cue_out": 544,
              "cue_in_sec": 15.0,
              "cue_out_sec": 255.0,
              "duration_sec": 260.0,
              "playable_sec": 240.0,
              "total_beats": 560,
              "pitch_shift_semitones": -1,
              "gain_db": 0.0,
              "fx": [],
              "loops": [],
              "cuts": [],
              "sections": [],
              "drop": 96,
              "mean_energy": 0.82
            }
          ],
          "transitions": [
            {
              "index": 0,
              "from_id": "trk_a",
              "to_id": "trk_b",
              "from_name": "Sunrise Anthem",
              "to_name": "Midnight Drive",
              "from_track_id": "trk_a",
              "to_track_id": "trk_b",
              "bpm_a": 126.0,
              "bpm_b": 128.0,
              "key_a": "8A",
              "key_b": "9A",
              "cue_in_a": 16,
              "cue_out_a": 496,
              "total_beats_a": 528,
              "cue_in_b": 32,
              "cue_out_b": 544,
              "total_beats_b": 560,
              "style": "riser_drop_swap",
              "beats": 16,
              "duration_sec": 7.56,
              "tempo_ramp": "s_curve",
              "use_stems": true,
              "stem_mode": "vocal_duck_a",
              "fx_out": {"kind": "echo_out", "at_beat": 488.0, "duration_beats": 8.0, "params": {"feedback": 0.55}},
              "fx_in": {"kind": "sub_drop", "at_beat": 32.0, "duration_beats": 2.5, "params": {"level": 0.42}},
              "loop_a": {"at_beat": 480.0, "length_beats": 4.0, "repeats": 2, "mode": "echo_fade", "role": "loop_out"},
              "loop_b": null,
              "curves": {
                "u": [0.0, 0.5, 1.0],
                "gain_a": [1.0, 0.7, 0.0],
                "gain_b": [0.0, 0.7, 1.0],
                "eq_a_low": [0.0, -0.5, -1.0],
                "eq_a_mid": [0.0, -0.1, -0.5],
                "eq_a_high": [0.0, 0.0, -0.3],
                "eq_b_low": [-1.0, -0.4, 0.0],
                "eq_b_mid": [-0.3, 0.0, 0.0],
                "eq_b_high": [-0.2, 0.0, 0.0],
                "filter_a_knob": [0.0, 0.2, 0.5],
                "filter_b_knob": [-0.3, 0.0, 0.0],
                "fx_a_wet": [0.0, 0.4, 0.8],
                "fx_b_wet": [0.2, 0.0, 0.0]
              },
              "metrics": {
                "ddsp_loss": 0.142,
                "ddsp_bass_clash": 0.04,
                "ddsp_improvement_pct": 31.4,
                "score": 0.91
              },
              "camelot_relation": "adjacent_+1",
              "camelot_score": 0.95,
              "audition": {
                "artifact_rel_path": "previews/tr_0.wav",
                "audio_url": "/api/audio/artifact/previews/tr_0.wav?p=proj-1",
                "total_duration_sec": 22.4,
                "transition_start_sec": 7.4,
                "transition_end_sec": 14.96,
                "transition_duration_sec": 7.56,
                "kick_shift_samples": -128,
                "kick_shift_ms": -2.9,
                "kick_confidence": 0.94,
                "mel_spectrogram": [[0.1, 0.5], [0.2, 0.8]]
              }
            }
          ],
          "notes": ["Transição suave no drop"],
          "estimated_duration_sec": 461.01,
          "yaml": "version: 1\\n",
          "can_undo": true,
          "can_redo": false,
          "undo_label": "Estilo da transição #1",
          "redo_label": null,
          "undo_count": 3,
          "redo_count": 0
        }
        """

        let plan = try decoder.decode(MixPlanData.self, from: Data(json.utf8))
        XCTAssertEqual(plan.version, 7)
        XCTAssertEqual(plan.etag, "v7-abc123")
        XCTAssertEqual(plan.master.energyArc, .club_peak)
        XCTAssertEqual(plan.master.mixMode, .festival)
        XCTAssertEqual(plan.master.creativity, .festival)
        XCTAssertEqual(plan.canUndo, true)
        XCTAssertEqual(plan.canRedo, false)
        XCTAssertEqual(plan.undoLabel, "Estilo da transição #1")
        XCTAssertEqual(plan.undoCount, 3)

        XCTAssertEqual(plan.tracks.count, 2)
        XCTAssertEqual(plan.tracks[0].fx.first?.kind, .noise_riser)
        XCTAssertEqual(plan.tracks[0].loops.first?.mode, .ramp_hpf)
        XCTAssertEqual(plan.tracks[0].cuts.first?.startBeat, 256)
        XCTAssertEqual(plan.tracks[0].drops, [128, 320])
        XCTAssertEqual(plan.tracks[1].drops, [])

        let tr = try XCTUnwrap(plan.transitions.first)
        XCTAssertEqual(tr.cueInA, 16)
        XCTAssertEqual(tr.cueOutA, 496)
        XCTAssertEqual(tr.totalBeatsA, 528)
        XCTAssertEqual(tr.cueInB, 32)
        XCTAssertEqual(tr.cueOutB, 544)
        XCTAssertEqual(tr.totalBeatsB, 560)
        XCTAssertEqual(tr.style, .riser_drop_swap)
        XCTAssertEqual(tr.tempoRamp, .s_curve)
        XCTAssertEqual(tr.stemMode, .vocal_duck_a)
        XCTAssertEqual(tr.fxOut?.kind, .echo_out)
        XCTAssertEqual(tr.fxIn?.kind, .sub_drop)
        XCTAssertEqual(tr.loopA?.role, .loop_out)
        XCTAssertNil(tr.loopB)
        XCTAssertEqual(tr.audition?.kickShiftSamples, -128)
        XCTAssertEqual(tr.audition?.melSpectrogram.count, 2)
    }

    func testDecodeStudioSnapshotFull() throws {
        let json = """
        {
          "version": "0.9.4",
          "studio_root": "/tmp/studio",
          "workspace": "/tmp/studio/proj-1",
          "project": {
            "id": "proj-1",
            "name": "Club Friday",
            "description": "Set principal",
            "path": "/tmp/studio/proj-1",
            "is_managed": true,
            "exists": true,
            "is_active": true,
            "track_count": 1,
            "has_plan": false,
            "transition_count": 0,
            "estimated_duration_sec": null,
            "has_render": true,
            "review_score": 88.5,
            "created_at": 1700000000.0,
            "updated_at": 1700000100.0,
            "last_opened_at": 1700000200.0
          },
          "projects": [],
          "active_model_path": "/tmp/studio/models/policy.pt",
          "ui_state": {
            "active_tab": "studio",
            "selected_track_id": "trk_1",
            "mix_selection": {"kind": "track", "index": 0}
          },
          "missing_files": ["deleted_track.wav"],
          "tracks": [
            {
              "track_id": "trk_1",
              "name": "Track One",
              "filename": "track_one.wav",
              "path": "/tmp/studio/proj-1/tracks/track_one.wav",
              "bpm": 124.0,
              "duration": 210.5,
              "key": "8A",
              "key_name": "A minor",
              "key_short": "Am",
              "key_confidence": 0.91,
              "lufs": -9.8,
              "true_peak_db": -0.3,
              "mean_energy": 0.72,
              "vocal_density": 0.19,
              "beats_count": 434,
              "downbeats_count": 108,
              "drop": 128,
              "sections": [{"start_beat": 0, "end_beat": 64, "label": "intro", "energy": 0.3}],
              "cue_in_candidates": [0, 32],
              "cue_out_candidates": [384, 416],
              "loop_candidates": null,
              "highlights": null,
              "risers": [[96, 128]],
              "hits": [128],
              "has_waveform": true
            }
          ],
          "plan": null,
          "last_render": {
            "filename": "mix_master.wav",
            "artifact_rel_path": "renders/mix_master.wav",
            "preview_rel_path": "renders/mix_preview.wav",
            "diagnostic_rel_path": "renders/diagnostic.png",
            "cue_rel_path": "renders/mix.cue",
            "audio_url": "/api/audio/artifact/renders/mix_master.wav?p=proj-1",
            "preview_url": "/api/audio/artifact/renders/mix_preview.wav?p=proj-1",
            "diagnostic_url": "/api/audio/artifact/renders/diagnostic.png?p=proj-1",
            "cue_url": "/api/audio/artifact/renders/mix.cue?p=proj-1",
            "cue_filename": "mix.cue",
            "exported_path": "/tmp/studio/proj-1/renders/mix_master.wav",
            "duration_seconds": 412.5,
            "lufs": -14.0,
            "true_peak_db": -1.0,
            "sr": 44100,
            "transition_spans_sec": [[180.0, 195.5]],
            "tracklist": [
              {"index": 0, "id": "trk_1", "name": "Track One", "start_sec": 0.0, "timestamp": "00:00", "bpm": 124.0, "key": "8A"}
            ],
            "waveform": {"amp": [0.2, 0.8], "low": [0.1, 0.6], "mid": [0.1, 0.4], "high": [0.05, 0.2]}
          },
          "last_review": null,
          "pending_review": null,
          "fx_preview": null,
          "models": [
            {"name": "policy.pt", "path": "/tmp/studio/models/policy.pt", "size_kb": 420.5, "modified": 1700000050.0}
          ],
          "jobs": [
            {"id": "job-1", "kind": "render", "status": "done", "progress": 1.0, "message": "Pronto", "logs": ["OK"], "extra": {}, "result": null, "error": null}
          ],
          "train_history": [
            {"epoch": 1, "loss": 1.42, "accuracy": 58.0}
          ],
          "last_train": null,
          "training_data": {
            "reviewed_transitions": 12,
            "style_changed": 5,
            "flag_forced": 1,
            "free_changes": 4,
            "unknown_origin": 0
          },
          "listening_tests": {
            "all": {"total": 10, "net_wins": 6, "rule_wins": 2, "ties": 2},
            "model_path": "/tmp/studio/models/policy.pt",
            "model": {"total": 4, "net_wins": 3, "rule_wins": 0, "ties": 1}
          },
          "learning": {
            "fitted": true, "preferences": 4, "votes": 2, "votes_total": 3, "edits": 1, "reviews": 1,
            "skipped": 0, "reset_at": null, "fitted_at": 1700000100.0,
            "recent": [
              {"winner": "echo_out", "loser": "bass_swap", "source": "ab_vote",
               "winner_title": "Eco na saída", "loser_title": "Troca de graves"}
            ]
          }
        }
        """

        let snap = try decoder.decode(StudioSnapshot.self, from: Data(json.utf8))
        XCTAssertEqual(snap.project.name, "Club Friday")
        XCTAssertEqual(snap.uiState.activeTab, .mix) // legacy "studio" maps to .mix
        XCTAssertEqual(snap.uiState.mixSelection, .track(index: 0))
        XCTAssertEqual(snap.missingFiles, ["deleted_track.wav"])
        XCTAssertEqual(snap.tracks.count, 1)
        XCTAssertEqual(snap.lastRender?.tracklist?.first?.timestamp, "00:00")
        XCTAssertEqual(snap.jobs.first?.status, .done)
        XCTAssertEqual(snap.learning?.votes, 2)
        XCTAssertEqual(snap.learning?.edits, 1)
        XCTAssertEqual(snap.learning?.recent.first?.winner, .echo_out)
        XCTAssertEqual(snap.learning?.recent.first?.loserTitle, "Troca de graves")
        XCTAssertEqual(snap.learning?.isEmpty, false)
        // Sem `learning` (servidor antigo) o resumo fica ausente, sem quebrar o resto
        let legacy = try decoder.decode(
            StudioSnapshot.self,
            from: Data(#"{"project": {"id": "p1", "name": "X"}}"#.utf8)
        )
        XCTAssertNil(legacy.learning)
        // A aba do treino manual saiu: projetos que a tinham aberta voltam ao Mix
        XCTAssertEqual(StudioTab.from(rawOrLegacy: "trainer"), .mix)
        XCTAssertFalse(StudioTab.allCases.map(\.rawValue).contains("trainer"))
    }

    func testDecodeAbTestDataSameStyleAndPair() throws {
        let sameStyleJSON = """
        {
          "same_style": true,
          "style": "bass_swap",
          "style_title": "Troca de graves"
        }
        """
        let same = try decoder.decode(AbTestData.self, from: Data(sameStyleJSON.utf8))
        if case let .sameStyle(style, styleTitle, exhausted, _) = same {
            XCTAssertEqual(style, .bass_swap)
            XCTAssertEqual(styleTitle, "Troca de graves")
            XCTAssertFalse(exhausted)
            XCTAssertNil(same.exhausted)
        } else {
            XCTFail("Expected .sameStyle")
        }

        let exhaustedJSON = """
        {
          "same_style": true,
          "exhausted": true,
          "message": "Todas as combinações já foram testadas."
        }
        """
        let exhaustedData = try decoder.decode(AbTestData.self, from: Data(exhaustedJSON.utf8))
        XCTAssertEqual(exhaustedData.exhausted, true)
        if case let .sameStyle(_, _, isExhausted, message) = exhaustedData {
            XCTAssertTrue(isExhausted)
            XCTAssertEqual(message, "Todas as combinações já foram testadas.")
        } else {
            XCTFail("Expected exhausted .sameStyle")
        }

        let pairJSON = """
        {
          "same_style": false,
          "test_id": "ab_9f8e7d",
          "transition_index": 2,
          "from_name": "Alpha",
          "to_name": "Beta",
          "a": {
            "audio_url": "/api/audio/artifact/previews/abtest_ab_9f8e7d_a.wav?p=proj-1",
            "total_duration_sec": 24.0,
            "transition_start_sec": 8.0,
            "transition_end_sec": 16.0
          },
          "b": {
            "audio_url": "/api/audio/artifact/previews/abtest_ab_9f8e7d_b.wav?p=proj-1",
            "total_duration_sec": 24.0,
            "transition_start_sec": 8.0,
            "transition_end_sec": 16.0
          }
        }
        """
        let pair = try decoder.decode(AbTestData.self, from: Data(pairJSON.utf8))
        if case let .pair(testId, idx, fromName, toName, a, b) = pair {
            XCTAssertEqual(testId, "ab_9f8e7d")
            XCTAssertEqual(idx, 2)
            XCTAssertEqual(fromName, "Alpha")
            XCTAssertEqual(toName, "Beta")
            XCTAssertEqual(a.transitionStartSec, 8.0)
            XCTAssertEqual(b.transitionEndSec, 16.0)
        } else {
            XCTFail("Expected .pair")
        }

        let voteJSON = """
        {
          "winner": "alternative",
          "choice": "a",
          "a_role": "alternative",
          "b_role": "mix",
          "a_style": "echo_out",
          "b_style": "bass_swap",
          "a_style_title": "Eco na saída",
          "b_style_title": "Troca de graves",
          "current_style": "bass_swap",
          "current_style_title": "Troca de graves",
          "needs_preferred": false,
          "preferred_style": null,
          "preferred_style_title": null,
          "learned": [
            {"winner": "echo_out", "winner_title": "Eco na saída", "loser": "bass_swap", "loser_title": "Troca de graves"}
          ],
          "learning": {"fitted": true, "preferences": 1, "votes": 1, "votes_total": 1, "edits": 0, "reviews": 0, "skipped": 0, "recent": []}
        }
        """
        let voteRes = try decoder.decode(AbVoteResult.self, from: Data(voteJSON.utf8))
        XCTAssertEqual(voteRes.winner, .alternative)
        XCTAssertEqual(voteRes.choice, .a)
        XCTAssertEqual(voteRes.aRole, .alternative)
        XCTAssertEqual(voteRes.bRole, .mix)
        XCTAssertEqual(voteRes.aStyle, .echo_out)
        XCTAssertEqual(voteRes.currentStyle, .bass_swap)
        XCTAssertFalse(voteRes.needsPreferred)
        XCTAssertEqual(voteRes.learned.map(\.loser), [.bass_swap])
        XCTAssertEqual(voteRes.learning?.votes, 1)

        // "Nenhuma", 1º passo: só revela e pede o estilo que você usaria
        let revealJSON = """
        {
          "winner": "neither", "choice": "neither",
          "a_role": "mix", "b_role": "model", "a_style": "backspin_cut", "b_style": "bass_swap",
          "a_style_title": "Spinback no prato", "b_style_title": "Troca de graves",
          "current_style": "backspin_cut", "current_style_title": "Spinback no prato",
          "needs_preferred": true, "preferred_style": null, "preferred_style_title": null, "learned": []
        }
        """
        let reveal = try decoder.decode(AbVoteResult.self, from: Data(revealJSON.utf8))
        XCTAssertEqual(AbVoteChoice.neither.rawValue, "neither")
        XCTAssertEqual(reveal.winner, .neither)
        XCTAssertTrue(reveal.needsPreferred)
        XCTAssertEqual(reveal.bRole, .model)
        XCTAssertTrue(reveal.learned.isEmpty)
        XCTAssertNil(reveal.learning)

        // 2º passo: o estilo escolhido ganha das duas versões
        let preferredJSON = """
        {
          "winner": "neither", "choice": "neither",
          "a_role": "mix", "b_role": "model", "a_style": "backspin_cut", "b_style": "bass_swap",
          "a_style_title": "Spinback no prato", "b_style_title": "Troca de graves",
          "needs_preferred": false, "preferred_style": "filter_sweep", "preferred_style_title": "Varredura de filtro",
          "learned": [
            {"winner": "filter_sweep", "winner_title": "Varredura de filtro", "loser": "backspin_cut", "loser_title": "Spinback no prato"},
            {"winner": "filter_sweep", "winner_title": "Varredura de filtro", "loser": "bass_swap", "loser_title": "Troca de graves"}
          ]
        }
        """
        let preferred = try decoder.decode(AbVoteResult.self, from: Data(preferredJSON.utf8))
        XCTAssertEqual(preferred.preferredStyle, .filter_sweep)
        XCTAssertEqual(Set(preferred.learned.map(\.loser)), [.backspin_cut, .bass_swap])
    }

    func testDecodeCamelotMatrixAndFxPreview() throws {
        let camelotJSON = """
        {
          "tracks": [
            {"track_id": "t1", "name": "Track 1", "bpm": 125.0, "key": "8A", "key_short": "Am", "camelot_num": 8, "camelot_letter": "A", "energy": 0.72}
          ],
          "compatible_pairs": [
            {"from_id": "t1", "to_id": "t2", "score": 0.95, "relation": "adjacent_+1", "pitch_shift": 0}
          ]
        }
        """
        let matrix = try decoder.decode(CamelotMatrixData.self, from: Data(camelotJSON.utf8))
        XCTAssertEqual(matrix.tracks.first?.camelotLetter, .A)
        XCTAssertEqual(matrix.compatiblePairs.first?.score, 0.95)

        let fxJSON = """
        {
          "track_id": "t1",
          "track_name": "Track 1",
          "kind": "spiral_echo",
          "at_beat": 64.0,
          "duration_beats": 8.0,
          "params": {"subdivision": 0.5, "pitch_ratio": 1.06},
          "wet_rel_path": "previews/fx_wet.wav",
          "dry_rel_path": "previews/fx_dry.wav",
          "wet_url": "/api/audio/artifact/previews/fx_wet.wav",
          "dry_url": "/api/audio/artifact/previews/fx_dry.wav",
          "window_start_beat": 56.0,
          "window_end_beat": 80.0,
          "fx_start_sec": 3.84,
          "fx_end_sec": 7.68,
          "duration_sec": 11.52,
          "mel_spectrogram": [[0.1, 0.2], [0.3, 0.4]]
        }
        """
        let preview = try decoder.decode(FxPreviewData.self, from: Data(fxJSON.utf8))
        XCTAssertEqual(preview.kind, .spiral_echo)
        XCTAssertEqual(preview.params["pitch_ratio"]?.doubleValue, 1.06)
        XCTAssertEqual(preview.melSpectrogram.count, 2)
    }

    func testDecodeLlmTranscriptPartsAllKindsAndSavedReviewDetail() throws {
        let json = """
        {
          "review_id": "rev_20261122_01",
          "created_at": 1700001000.0,
          "duration_seconds": 18.4,
          "conflict": false,
          "project_id": "proj-1",
          "project_name": "Club Friday",
          "plan_path": "/tmp/proj/mix.yaml",
          "model_id": "gemini-4-neon",
          "verdict": "improved",
          "summary": "Corrigidos os conflitos de grave e alinhamento de compasso.",
          "highlights": ["Bass clash reduzido em 62%"],
          "remaining_recommendations": ["Considere stems na transição 2"],
          "score_before": 71.2,
          "score_after": 89.6,
          "score_delta": 18.4,
          "critical_before": 2,
          "critical_after": 0,
          "warning_before": 3,
          "warning_after": 1,
          "audit_before": {"overall_score": 71.2, "critical_count": 2, "warning_count": 3, "issues": []},
          "audit_after": {"overall_score": 89.6, "critical_count": 0, "warning_count": 1, "issues": []},
          "issues_before": [],
          "issues_after": [],
          "changes": [],
          "turns_used": 4,
          "usage": {"input_tokens": 1200, "output_tokens": 450, "total_tokens": 1650, "reasoning_tokens": 300},
          "notes_added": ["Ajuste aplicado via IA"],
          "progress_logs": ["Iniciando revisão...", "Concluído."],
          "transcript": [
            {
              "index": 0,
              "id": "msg-1",
              "role": "assistant",
              "phase": "agent",
              "turn": 1,
              "parts": [
                {"kind": "reasoning", "text": "Analisando transição 0 para evitar choque de grave."},
                {"kind": "text", "text": "Vou ajustar a transição 0 para bass_swap."},
                {
                  "kind": "tool_call",
                  "tool_call_id": "tc_1",
                  "tool_name": "set_transition_style",
                  "tool_args": {"index": 0, "style": "bass_swap"},
                  "tool_args_raw": "{\\"index\\":0,\\"style\\":\\"bass_swap\\"}"
                }
              ],
              "usage": {"input_tokens": 500, "output_tokens": 120}
            },
            {
              "index": 1,
              "id": "msg-2",
              "role": "tool",
              "phase": "agent",
              "turn": 1,
              "parts": [
                {
                  "kind": "tool_result",
                  "tool_call_id": "tc_1",
                  "tool_name": "set_transition_style",
                  "is_error": false,
                  "result": {"ok": true, "score": 89.6}
                }
              ]
            },
            {
              "index": 2,
              "id": "msg-3",
              "role": "user",
              "phase": "agent",
              "turn": 0,
              "parts": [
                {
                  "kind": "file",
                  "media_type": "image/png",
                  "filename": "diagnostic.png",
                  "size_bytes": 48120
                }
              ]
            }
          ]
        }
        """

        let detail = try decoder.decode(SavedReviewDetail.self, from: Data(json.utf8))
        XCTAssertEqual(detail.reviewId, "rev_20261122_01")
        XCTAssertEqual(detail.report.verdict, .improved)
        XCTAssertEqual(detail.report.usage.reasoningTokens, 300)
        XCTAssertEqual(detail.transcript.count, 3)

        let p0 = detail.transcript[0].parts
        XCTAssertEqual(p0.count, 3)
        if case let .text(kind, text) = p0[0] {
            XCTAssertEqual(kind, "reasoning")
            XCTAssertTrue(text.contains("choque de grave"))
        } else {
            XCTFail("Expected reasoning text part")
        }
        if case let .text(kind, text) = p0[1] {
            XCTAssertEqual(kind, "text")
            XCTAssertTrue(text.contains("bass_swap"))
        } else {
            XCTFail("Expected text part")
        }
        if case let .toolCall(kind, callId, name, args, raw) = p0[2] {
            XCTAssertEqual(kind, "tool_call")
            XCTAssertEqual(callId, "tc_1")
            XCTAssertEqual(name, "set_transition_style")
            XCTAssertEqual(args.objectValue?["style"]?.stringValue, "bass_swap")
            XCTAssertNotNil(raw)
        } else {
            XCTFail("Expected toolCall part")
        }

        let p1 = detail.transcript[1].parts
        if case let .toolResult(kind, callId, name, isError, result) = p1[0] {
            XCTAssertEqual(kind, "tool_result")
            XCTAssertEqual(callId, "tc_1")
            XCTAssertEqual(name, "set_transition_style")
            XCTAssertFalse(isError)
            XCTAssertEqual(result.objectValue?["ok"]?.boolValue, true)
        } else {
            XCTFail("Expected toolResult part")
        }

        let p2 = detail.transcript[2].parts
        if case let .file(mediaType, filename, sizeBytes) = p2[0] {
            XCTAssertEqual(mediaType, "image/png")
            XCTAssertEqual(filename, "diagnostic.png")
            XCTAssertEqual(sizeBytes, 48120)
        } else {
            XCTFail("Expected file part")
        }

        // Also test builtin_tool_call and builtin_tool_return variants
        let builtinCallJSON = """
        {"kind":"builtin_tool_call","tool_call_id":"btc_1","tool_name":"inspect_audio","tool_args":{"idx":0}}
        """
        let builtinCall = try decoder.decode(LlmTranscriptPart.self, from: Data(builtinCallJSON.utf8))
        XCTAssertEqual(builtinCall.kindName, "builtin_tool_call")

        let builtinReturnJSON = """
        {"kind":"builtin_tool_return","tool_call_id":"btc_1","tool_name":"inspect_audio","is_error":true,"result":"timeout"}
        """
        let builtinReturn = try decoder.decode(LlmTranscriptPart.self, from: Data(builtinReturnJSON.utf8))
        if case let .toolResult(kind, _, _, isError, res) = builtinReturn {
            XCTAssertEqual(kind, "builtin_tool_return")
            XCTAssertTrue(isError)
            XCTAssertEqual(res.stringValue, "timeout")
        } else {
            XCTFail("Expected builtin_tool_return as .toolResult")
        }
    }

    func testDecodePendingReviewData() throws {
        let json = """
        {
          "review": {
            "review_id": "rev_pending_1",
            "model_id": "gemini-4-neon",
            "verdict": "impeccable",
            "summary": "Ótima estrutura, pequenos ajustes sugeridos.",
            "highlights": ["Transição 1 impecável"],
            "remaining_recommendations": [],
            "score_before": 82.0,
            "score_after": 94.5,
            "score_delta": 12.5,
            "critical_before": 1,
            "critical_after": 0,
            "warning_before": 2,
            "warning_after": 0,
            "audit_before": {"overall_score": 82.0, "issues": []},
            "audit_after": {"overall_score": 94.5, "issues": []},
            "issues_before": [],
            "issues_after": [],
            "changes": [
              {
                "step": 1,
                "tool": "update_transition",
                "target": "transition:0",
                "summary": "Trocado para bass_swap em 16 beats",
                "reason": "Evitar choque de graves",
                "score_before": 0.72,
                "score_after": 0.91,
                "metrics_before": {"ddsp_bass_clash": 0.41},
                "metrics_after": {"ddsp_bass_clash": 0.05},
                "pair": ["Track A", "Track B"],
                "style_before": "eq_blend",
                "style_after": "bass_swap",
                "issue_codes": ["BASS_CLASH_HIGH"]
              }
            ],
            "turns_used": 3,
            "usage": {"total_tokens": 980},
            "notes_added": []
          },
          "created_at": 1700002222.0,
          "user_changes": [
            "Faixa 1: cue_in mudou de 16 para 32",
            "Transição 0: duração mudou de 16 para 32 beats"
          ]
        }
        """

        let pending = try decoder.decode(PendingReviewData.self, from: Data(json.utf8))
        XCTAssertEqual(pending.review.verdict, .impeccable)
        XCTAssertEqual(pending.createdAt, 1700002222.0)
        XCTAssertEqual(pending.userChanges.count, 2)
        XCTAssertEqual(pending.review.changes.first?.styleAfter, "bass_swap")
        XCTAssertEqual(pending.review.changes.first?.issueCodes, ["BASS_CLASH_HIGH"])
    }
}

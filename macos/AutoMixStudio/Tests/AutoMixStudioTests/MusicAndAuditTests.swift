import XCTest
@testable import AutoMixCore

final class MusicAndAuditTests: XCTestCase {
    func testCamelotColorsAndParsing() {
        XCTAssertEqual(MusicMetadata.camelotColors.count, 12)
        for number in 1...12 {
            let color = MusicMetadata.camelotColors[number]
            XCTAssertNotNil(color, "Missing Camelot color for \(number)")
            XCTAssertTrue(color?.hex.hasPrefix("#") == true)
            XCTAssertFalse(color?.bg.isEmpty ?? true)
            XCTAssertTrue(color?.text.hasPrefix("#") == true)
        }

        XCTAssertEqual(MusicMetadata.parseCamelotNumber("1A"), 1)
        XCTAssertEqual(MusicMetadata.parseCamelotNumber("12B"), 12)
        XCTAssertEqual(MusicMetadata.parseCamelotNumber("  9a "), 9)
        XCTAssertEqual(MusicMetadata.parseCamelotNumber("0B"), 1)
        XCTAssertEqual(MusicMetadata.parseCamelotNumber("15A"), 12)
        XCTAssertEqual(MusicMetadata.parseCamelotNumber(""), 8)
        XCTAssertEqual(MusicMetadata.parseCamelotNumber("Am"), 8)
        XCTAssertEqual(MusicMetadata.camelotStyle("4A"), MusicMetadata.camelotColors[4])
        XCTAssertEqual(MusicMetadata.camelotStyle("invalid"), MusicMetadata.camelotColors[8])
    }

    func testAll24CamelotKeysMapped() {
        XCTAssertEqual(MusicMetadata.camelotKeysMap.count, 24)
        for num in 1...12 {
            for letter in ["A", "B"] {
                let code = "\(num)\(letter)"
                let musical = MusicMetadata.camelotKeysMap[code]
                XCTAssertNotNil(musical, "Missing musical key mapping for \(code)")
                XCTAssertFalse(musical?.isEmpty ?? true)
            }
        }
        XCTAssertEqual(MusicMetadata.camelotKeysMap["8A"], "Am")
        XCTAssertEqual(MusicMetadata.camelotKeysMap["8B"], "C")
    }

    func testAll11TransitionStylesHaveMetadata() {
        XCTAssertEqual(TransitionStyle.allCases.count, 11)
        XCTAssertEqual(MusicMetadata.transitionStyleMeta.count, 11)
        for style in TransitionStyle.allCases {
            let meta = MusicMetadata.transitionStyleMeta[style]
            XCTAssertNotNil(meta, "Missing TransitionStyleMeta for \(style.rawValue)")
            XCTAssertFalse(meta?.title.isEmpty ?? true)
            XCTAssertFalse(meta?.dj.isEmpty ?? true)
            XCTAssertFalse(meta?.desc.isEmpty ?? true)
            XCTAssertTrue(meta?.color.hasPrefix("#") == true)
        }
        XCTAssertEqual(MusicMetadata.transitionStyleMeta[.crossfade]?.title, "Crossfade")
    }

    func testAll15EffectsAndDefaults() {
        XCTAssertEqual(EffectKind.allCases.count, 15)
        XCTAssertEqual(MusicMetadata.effectMeta.count, 15)
        for kind in EffectKind.allCases {
            let meta = MusicMetadata.effectMeta[kind]
            XCTAssertNotNil(meta, "Missing EffectMeta for \(kind.rawValue)")
            XCTAssertFalse(meta?.title.isEmpty ?? true)
            XCTAssertFalse(meta?.desc.isEmpty ?? true)
            XCTAssertTrue(meta?.color.hasPrefix("#") == true)
            XCTAssertFalse(meta?.defaults.isEmpty ?? true)
        }

        // Verify exact defaults structure for all 15 effects
        XCTAssertEqual(MusicMetadata.effectMeta[.beat_repeat]?.defaults["divisions"]?.arrayValue?.count, 3)
        XCTAssertEqual(MusicMetadata.effectMeta[.beat_repeat]?.defaults["hpf_start_hz"]?.intValue, 160)
        XCTAssertEqual(MusicMetadata.effectMeta[.filter_sweep]?.defaults["mode"]?.stringValue, "hp")
        XCTAssertEqual(MusicMetadata.effectMeta[.filter_sweep]?.defaults["q"]?.doubleValue, 1.4)
        XCTAssertEqual(MusicMetadata.effectMeta[.echo_out]?.defaults["subdivision"]?.doubleValue, 0.75)
        XCTAssertEqual(MusicMetadata.effectMeta[.echo_out]?.defaults["tail_beats"]?.intValue, 4)
        XCTAssertEqual(MusicMetadata.effectMeta[.reverb_wash]?.defaults["room_size"]?.doubleValue, 0.85)
        XCTAssertEqual(MusicMetadata.effectMeta[.vinyl_brake]?.defaults["curve_power"]?.doubleValue, 2.2)
        XCTAssertEqual(MusicMetadata.effectMeta[.flanger]?.defaults["period_beats"]?.doubleValue, 4.0)
        XCTAssertEqual(MusicMetadata.effectMeta[.eq_kill]?.defaults["band"]?.stringValue, "low")
        XCTAssertEqual(MusicMetadata.effectMeta[.backspin]?.defaults["speed_end"]?.doubleValue, 5.5)
        XCTAssertEqual(MusicMetadata.effectMeta[.trans_gate]?.defaults["duty"]?.doubleValue, 0.45)
        XCTAssertEqual(MusicMetadata.effectMeta[.phaser]?.defaults["min_hz"]?.intValue, 260)
        XCTAssertEqual(MusicMetadata.effectMeta[.noise_riser]?.defaults["mode"]?.stringValue, "up")
        XCTAssertEqual(MusicMetadata.effectMeta[.spiral_echo]?.defaults["pitch_ratio"]?.doubleValue, 1.06)
        XCTAssertEqual(MusicMetadata.effectMeta[.bitcrush]?.defaults["bits"]?.intValue, 6)
        XCTAssertEqual(MusicMetadata.effectMeta[.bitcrush]?.defaults["ramp"]?.boolValue, true)
        XCTAssertEqual(MusicMetadata.effectMeta[.slip_roll]?.defaults["loop_beats"]?.doubleValue, 0.5)
        XCTAssertEqual(MusicMetadata.effectMeta[.sub_drop]?.defaults["start_hz"]?.intValue, 92)
    }

    func testAll5EnergyArcsAndDomainDictionaries() {
        XCTAssertEqual(EnergyArc.allCases.count, 5)
        XCTAssertEqual(MusicMetadata.energyArcs.count, 5)
        for arc in EnergyArc.allCases {
            let opt = MusicMetadata.energyArcs.first(where: { $0.value == arc })
            XCTAssertNotNil(opt, "Missing EnergyArcOption for \(arc.rawValue)")
            XCTAssertEqual(opt?.curve.count, 6)
            XCTAssertTrue(opt?.curve.allSatisfy { $0 >= 0.0 && $0 <= 1.0 } == true)
            XCTAssertEqual(MusicMetadata.energyArcTitle(arc), opt?.title)
            XCTAssertEqual(MusicMetadata.energyArcTitle(arc.rawValue), opt?.title)
        }
        XCTAssertEqual(MusicMetadata.energyArcTitle("custom_arc"), "custom_arc")

        XCTAssertEqual(MusicMetadata.mixModes.count, MixMode.allCases.count)
        XCTAssertEqual(MusicMetadata.creativityLevels.count, CreativityLevel.allCases.count)
        XCTAssertEqual(MusicMetadata.loopModeLabels.count, LoopMode.allCases.count)
        XCTAssertEqual(MusicMetadata.rampLabels.count, RampCurve.allCases.count)
        XCTAssertEqual(MusicMetadata.stemModeLabels.count, StemMode.allCases.count)
        XCTAssertEqual(MusicMetadata.sectionMeta.count, SectionLabel.allCases.count)
    }

    func testTimeFormatting() {
        XCTAssertEqual(MusicMetadata.formatTime(0), "0:00")
        XCTAssertEqual(MusicMetadata.formatTime(59.9), "0:59")
        XCTAssertEqual(MusicMetadata.formatTime(60), "1:00")
        XCTAssertEqual(MusicMetadata.formatTime(125.4), "2:05")
        XCTAssertEqual(MusicMetadata.formatTime(-5), "0:00")
        XCTAssertEqual(MusicMetadata.formatTime(.nan), "0:00")
        XCTAssertEqual(MusicMetadata.formatTime(.infinity), "0:00")

        XCTAssertEqual(MusicMetadata.formatTimePrecise(0), "0:00.0")
        XCTAssertEqual(MusicMetadata.formatTimePrecise(65.34), "1:05.3")
        XCTAssertEqual(MusicMetadata.formatTimePrecise(-1), "0:00.0")
        XCTAssertEqual(MusicMetadata.formatTimePrecise(.nan), "0:00.0")
    }

    func testAuditTranslatorAll23CodesAndSoloSafeEffects() {
        XCTAssertEqual(MusicMetadata.soloSafeEffects.count, 11)
        for forbidden in [EffectKind.vinyl_brake, .backspin, .echo_out, .spiral_echo] {
            XCTAssertFalse(MusicMetadata.soloSafeEffects.contains(forbidden))
        }

        let expectedCodes = [
            "BASS_CLASH_HIGH",
            "BASS_CLASH_MODERATE",
            "VOCAL_CLASH_HIGH",
            "HARMONIC_CLASH",
            "BPM_JUMP_LARGE",
            "TEMPO_RAMP_MISMATCH",
            "DDSP_UNDERPERFORMING",
            "MISSING_DDSP_CURVES",
            "LOUDNESS_CONTINUITY_DIP",
            "STYLE_FX_MISMATCH",
            "FX_OUT_OF_BOUNDS",
            "LOOP_OUT_OF_BOUNDS",
            "CUE_IN_NOT_BAR_ALIGNED",
            "CUE_OUT_NOT_BAR_ALIGNED",
            "SOLO_TOO_SHORT",
            "PITCH_SHIFT_EXCESSIVE",
            "ENERGY_ARC_MISMATCH",
            "REPETITIVE_STYLES",
            "KEY_CHANGE_IN_TRANSITION",
            "SOLO_STOP_FX",
            "SOLO_FX_OVERLAP",
            "SOLO_VOCAL_TRUNCATION",
            "CUT_NOT_BAR_ALIGNED",
        ]
        XCTAssertEqual(AuditTranslator.issueText.count, 23)
        for code in expectedCodes {
            let entry = AuditTranslator.issueText[code]
            XCTAssertNotNil(entry, "Missing AuditTranslator entry for \(code)")
            XCTAssertFalse(entry?.title.isEmpty ?? true)
            XCTAssertFalse(entry?.fix.isEmpty ?? true)

            let raw = AuditIssueData(severity: .warning, target: "transition:0", code: code, message: "tech \(code)", suggestion: "fallback")
            let plain = AuditTranslator.toPlainIssue(raw)
            XCTAssertEqual(plain.title, entry?.title)
            XCTAssertEqual(plain.fix, entry?.fix)
            XCTAssertEqual(plain.technical, "tech \(code)")
        }

        // Unknown code falls back to raw message/suggestion
        let unknown = AuditIssueData(severity: .info, target: "setlist", code: "UNKNOWN_CUSTOM", message: "Msg original", suggestion: "Fix original")
        let plainUnknown = AuditTranslator.toPlainIssue(unknown)
        XCTAssertEqual(plainUnknown.title, "Msg original")
        XCTAssertEqual(plainUnknown.fix, "Fix original")
    }

    func testIssuesForSortingFilteringAndWorstLevel() {
        let audit = MixAuditData(
            issues: [
                AuditIssueData(severity: .info, target: "transition:0", code: "REPETITIVE_STYLES", message: "info", resolved: false),
                AuditIssueData(severity: .critical, target: "transition:0", code: "BASS_CLASH_HIGH", message: "crit resolved", resolved: true),
                AuditIssueData(severity: .warning, target: "transition:0", code: "BPM_JUMP_LARGE", message: "warn", resolved: false),
                AuditIssueData(severity: .critical, target: "transition:0", code: "VOCAL_CLASH_HIGH", message: "crit active", resolved: false),
                AuditIssueData(severity: .critical, target: "track:trk_1", code: "SOLO_TOO_SHORT", message: "other target", resolved: false),
            ]
        )

        let trIssues = AuditTranslator.issuesFor(audit, target: "transition:0")
        XCTAssertEqual(trIssues.count, 3)
        XCTAssertEqual(trIssues.map(\.level), [.critical, .warning, .info])
        XCTAssertEqual(trIssues.first?.code, "VOCAL_CLASH_HIGH")
        XCTAssertEqual(AuditTranslator.worstLevel(trIssues), .critical)

        let warningOnly = trIssues.filter { $0.level != .critical }
        XCTAssertEqual(AuditTranslator.worstLevel(warningOnly), .warning)

        let infoOnly = trIssues.filter { $0.level == .info }
        XCTAssertNil(AuditTranslator.worstLevel(infoOnly))
        XCTAssertNil(AuditTranslator.worstLevel([]))
        XCTAssertTrue(AuditTranslator.issuesFor(nil, target: "transition:0").isEmpty)
    }
}

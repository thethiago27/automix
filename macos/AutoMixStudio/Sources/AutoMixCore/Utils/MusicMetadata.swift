import Foundation

// MARK: - Cores & Roda de Camelot

public struct CamelotColor: Hashable, Sendable {
    public let hex: String
    public let bg: String
    public let text: String

    public init(hex: String, bg: String, text: String) {
        self.hex = hex
        self.bg = bg
        self.text = text
    }
}

public enum MusicMetadata {
    /// Cores harmônicas oficiais da Roda de Camelot (1..12)
    public static let camelotColors: [Int: CamelotColor] = [
        1: CamelotColor(hex: "#34d399", bg: "rgba(52, 211, 153, 0.16)", text: "#6ee7b7"),
        2: CamelotColor(hex: "#10b981", bg: "rgba(16, 185, 129, 0.16)", text: "#34d399"),
        3: CamelotColor(hex: "#2dd4bf", bg: "rgba(45, 212, 191, 0.16)", text: "#5eead4"),
        4: CamelotColor(hex: "#22d3ee", bg: "rgba(34, 211, 238, 0.16)", text: "#67e8f9"),
        5: CamelotColor(hex: "#38bdf8", bg: "rgba(56, 189, 248, 0.16)", text: "#7dd3fc"),
        6: CamelotColor(hex: "#60a5fa", bg: "rgba(96, 165, 250, 0.16)", text: "#93c5fd"),
        7: CamelotColor(hex: "#818cf8", bg: "rgba(129, 140, 248, 0.16)", text: "#a5b4fc"),
        8: CamelotColor(hex: "#a78bfa", bg: "rgba(167, 139, 250, 0.18)", text: "#c4b5fd"),
        9: CamelotColor(hex: "#e879f9", bg: "rgba(232, 121, 249, 0.16)", text: "#f0abfc"),
        10: CamelotColor(hex: "#fb7185", bg: "rgba(251, 113, 133, 0.18)", text: "#fda4af"),
        11: CamelotColor(hex: "#fb923c", bg: "rgba(251, 146, 60, 0.18)", text: "#fdba74"),
        12: CamelotColor(hex: "#facc15", bg: "rgba(250, 204, 21, 0.16)", text: "#fde047"),
    ]

    public static func parseCamelotNumber(_ key: String) -> Int {
        let trimmed = key.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return 8 }
        var digits = ""
        for ch in trimmed {
            if ch.isNumber {
                digits.append(ch)
            } else {
                break
            }
        }
        guard !digits.isEmpty, digits.count <= 2 else { return 8 }
        let suffixIndex = trimmed.index(trimmed.startIndex, offsetBy: digits.count)
        guard suffixIndex < trimmed.endIndex else { return 8 }
        let letter = trimmed[suffixIndex]
        guard letter == "A" || letter == "a" || letter == "B" || letter == "b" else { return 8 }
        guard let num = Int(digits) else { return 8 }
        return max(1, min(12, num))
    }

    public static func camelotStyle(_ key: String) -> CamelotColor {
        let num = parseCamelotNumber(key)
        return camelotColors[num] ?? camelotColors[8]!
    }

    public static let camelotKeysMap: [String: String] = [
        "1A": "Abm", "2A": "Ebm", "3A": "Bbm", "4A": "Fm",
        "5A": "Cm", "6A": "Gm", "7A": "Dm", "8A": "Am",
        "9A": "Em", "10A": "Bm", "11A": "F#m", "12A": "C#m",
        "1B": "B", "2B": "F#", "3B": "Db", "4B": "Ab",
        "5B": "Eb", "6B": "Bb", "7B": "F", "8B": "C",
        "9B": "G", "10B": "D", "11B": "A", "12B": "E",
    ]

    // MARK: - Seções

    public struct SectionMeta: Hashable, Sendable {
        public let label: String
        public let color: String
        public let fill: String

        public init(label: String, color: String, fill: String) {
            self.label = label
            self.color = color
            self.fill = fill
        }
    }

    public static let sectionMeta: [SectionLabel: SectionMeta] = [
        .intro: SectionMeta(label: "INTRO", color: "#38bdf8", fill: "rgba(56, 189, 248, 0.12)"),
        .verse: SectionMeta(label: "VERSE", color: "#818cf8", fill: "rgba(129, 140, 248, 0.10)"),
        .buildup: SectionMeta(label: "BUILDUP", color: "#fbbf24", fill: "rgba(251, 191, 36, 0.16)"),
        .drop: SectionMeta(label: "DROP", color: "#fb7185", fill: "rgba(251, 113, 133, 0.16)"),
        .breakdown: SectionMeta(label: "BREAK", color: "#a78bfa", fill: "rgba(167, 139, 250, 0.14)"),
        .outro: SectionMeta(label: "OUTRO", color: "#34d399", fill: "rgba(52, 211, 153, 0.12)"),
    ]

    // MARK: - Estilos de Transição

    public struct TransitionStyleMeta: Hashable, Sendable {
        public let title: String
        public let dj: String
        public let desc: String
        public let color: String

        public init(title: String, dj: String, desc: String, color: String) {
            self.title = title
            self.dj = dj
            self.desc = desc
            self.color = color
        }
    }

    public static let transitionStyleMeta: [TransitionStyle: TransitionStyleMeta] = [
        .bass_swap: TransitionStyleMeta(
            title: "Troca de graves",
            dj: "Bass Swap",
            desc: "O grave de uma música é trocado pelo da outra num ponto exato, sem os dois tocarem juntos.",
            color: "#22d3ee"
        ),
        .eq_blend: TransitionStyleMeta(
            title: "Mistura longa",
            dj: "EQ Blend",
            desc: "As duas músicas se misturam aos poucos, equilibrando graves, médios e agudos.",
            color: "#34d399"
        ),
        .filter_sweep: TransitionStyleMeta(
            title: "Varredura de filtro",
            dj: "Filter Sweep",
            desc: "Um filtro afina a música que sai enquanto abre a que entra.",
            color: "#a78bfa"
        ),
        .echo_out: TransitionStyleMeta(
            title: "Saída com eco",
            dj: "Echo Out",
            desc: "A música que sai termina num eco no ritmo enquanto a próxima entra.",
            color: "#fbbf24"
        ),
        .stem_vocal_bridge: TransitionStyleMeta(
            title: "Ponte vocal",
            dj: "Vocal Bridge",
            desc: "Separa voz e instrumental para as vozes das duas músicas não se atropelarem.",
            color: "#f472b6"
        ),
        .drop_swap: TransitionStyleMeta(
            title: "Troca no drop",
            dj: "Drop Swap",
            desc: "Corte direto no drop da próxima música. Curto e de alto impacto.",
            color: "#fb7185"
        ),
        .vinyl_brake_cut: TransitionStyleMeta(
            title: "Freio de vinil",
            dj: "Vinyl Brake",
            desc: "A música para como um toca-discos freando e a próxima entra limpa.",
            color: "#fb923c"
        ),
        .loop_out_blend: TransitionStyleMeta(
            title: "Loop na saída",
            dj: "Loop-Out",
            desc: "Trava um groove instrumental em loop na música que sai enquanto a próxima entra limpa.",
            color: "#06b6d4"
        ),
        .backspin_cut: TransitionStyleMeta(
            title: "Spinback no prato",
            dj: "Backspin Cut",
            desc: "Giro reverso acelerado de vinil cortando direto para o impacto da próxima faixa.",
            color: "#f97316"
        ),
        .riser_drop_swap: TransitionStyleMeta(
            title: "Subida no drop",
            dj: "Riser Drop",
            desc: "Constrói tensão com Noise Riser + corte de grave e explode direto no drop da próxima música.",
            color: "#ec4899"
        ),
        .crossfade: TransitionStyleMeta(
            title: "Crossfade",
            dj: "Crossfade",
            desc: "Transição limpa só no volume (equal-power), sem EQ, filtros nem efeitos — ideal quando um efeito DJ não casa.",
            color: "#38bdf8"
        ),
    ]

    // MARK: - Modos de Mix & Criatividade

    public struct MixModeOption: Hashable, Sendable, Identifiable {
        public let value: MixMode
        public let title: String
        public let short: String
        public let desc: String
        public var id: MixMode { value }

        public init(value: MixMode, title: String, short: String, desc: String) {
            self.value = value
            self.title = title
            self.short = short
            self.desc = desc
        }
    }

    public static let mixModes: [MixModeOption] = [
        MixModeOption(
            value: .full,
            title: "Completo",
            short: "Full",
            desc: "Toca quase a música inteira da intro até o outro, sem cortes internos."
        ),
        MixModeOption(
            value: .club,
            title: "Club (Equilibrado)",
            short: "Club",
            desc: "Pula intros vazios e trechos parados longos, mantendo a jornada musical viva."
        ),
        MixModeOption(
            value: .quick_mix,
            title: "Quick Mix",
            short: "Quick",
            desc: "Seleciona o trecho principal (buildup + drop/refrão) com viradas ágeis."
        ),
        MixModeOption(
            value: .festival,
            title: "Festival",
            short: "Festival",
            desc: "Máxima energia: vai direto aos melhores drops, risers, rolls e cortes de impacto."
        ),
    ]

    public struct CreativityLevelOption: Hashable, Sendable, Identifiable {
        public let value: CreativityLevel
        public let title: String
        public let desc: String
        public var id: CreativityLevel { value }

        public init(value: CreativityLevel, title: String, desc: String) {
            self.value = value
            self.title = title
            self.desc = desc
        }
    }

    public static let creativityLevels: [CreativityLevelOption] = [
        CreativityLevelOption(
            value: .subtle,
            title: "Sutil",
            desc: "Foco em viradas limpas e efeitos mínimos."
        ),
        CreativityLevelOption(
            value: .club,
            title: "Club",
            desc: "Equilibrado: risers, loop-outs e cortes só onde brilham."
        ),
        CreativityLevelOption(
            value: .festival,
            title: "Festival",
            desc: "Agressivo: rolls, gates, sub drops, backspins e loops."
        ),
    ]

    // MARK: - Rótulos de Loop, Rampa & Stems

    public static let loopModeLabels: [LoopMode: String] = [
        .repeat: "Repetição limpa",
        .ramp_hpf: "Loop + filtro subindo (HPF)",
        .ramp_lpf: "Loop + filtro fechando (LPF)",
        .roll_halving: "Roll acelerando (1/2 → 1/4)",
        .echo_fade: "Loop + saída com eco",
    ]

    public static let rampLabels: [RampCurve: String] = [
        .s_curve: "Suave (curva S)",
        .linear: "Linear",
        .constant: "Sem rampa",
    ]

    public static let stemModeLabels: [StemMode: String] = [
        .none: "Desligada",
        .vocal_duck_a: "Abaixar a voz da música que sai",
        .vocal_bridge_a: "Ponte vocal",
        .drum_swap: "Trocar a bateria",
        .vocal_mashup_a: "Mashup: voz da música que sai sobre a que entra",
    ]

    // MARK: - Efeitos DJ (FX Lab)

    /// Efeitos contínuos/insert seguros para usar no meio (zona solo) de uma faixa sem silenciar o sinal seco.
    public static let soloSafeEffects: [EffectKind] = [
        .filter_sweep,
        .noise_riser,
        .slip_roll,
        .beat_repeat,
        .sub_drop,
        .reverb_wash,
        .phaser,
        .flanger,
        .trans_gate,
        .bitcrush,
        .eq_kill,
    ]

    public struct EffectMeta: Hashable, Sendable {
        /// Nome em português simples, usado em toda a interface.
        public let title: String
        /// Nome DJ em inglês, exibido só como texto secundário (vazio quando igual ao título).
        public let dj: String
        public let desc: String
        public let color: String
        public let defaults: [String: AnyCodable]

        public init(title: String, dj: String = "", desc: String, color: String, defaults: [String: AnyCodable]) {
            self.title = title
            self.dj = dj
            self.desc = desc
            self.color = color
            self.defaults = defaults
        }
    }

    public static let effectMeta: [EffectKind: EffectMeta] = [
        .beat_repeat: EffectMeta(
            title: "Repetição de batida",
            dj: "Beat Repeat",
            desc: "Repete trechos cada vez mais curtos para criar tensão antes do drop.",
            color: "#fb7185",
            defaults: [
                "divisions": .array([.double(0.5), .double(0.25), .double(0.125)]),
                "hpf_start_hz": .int(160),
                "hpf_end_hz": .int(2600),
            ]
        ),
        .filter_sweep: EffectMeta(
            title: "Varredura de filtro",
            dj: "Filter Sweep",
            desc: "Filtro que abre ou fecha aos poucos: corta graves, agudos ou dá cor.",
            color: "#22d3ee",
            defaults: [
                "mode": .string("hp"),
                "start_hz": .int(80),
                "end_hz": .int(4200),
                "q": .double(1.4),
            ]
        ),
        .echo_out: EffectMeta(
            title: "Eco",
            dj: "Echo Out",
            desc: "Eco no ritmo da música, alternando entre os lados.",
            color: "#fbbf24",
            defaults: [
                "subdivision": .double(0.75),
                "feedback": .double(0.55),
                "wet_mix": .double(0.75),
                "dry_fade_start": .double(0.35),
                "tail_beats": .int(4),
            ]
        ),
        .reverb_wash: EffectMeta(
            title: "Reverb crescente",
            dj: "Reverb Wash",
            desc: "Ambiência que cresce sem embolar o grave.",
            color: "#a78bfa",
            defaults: [
                "room_size": .double(0.85),
                "damping": .double(0.4),
                "wet_start": .double(0.05),
                "wet_end": .double(0.8),
                "dry_end": .double(0.2),
            ]
        ),
        .vinyl_brake: EffectMeta(
            title: "Freio de vinil",
            dj: "Vinyl Brake",
            desc: "A música desacelera até parar, como um toca-discos.",
            color: "#fb923c",
            defaults: [
                "curve_power": .double(2.2),
                "end_fade_ratio": .double(0.12),
            ]
        ),
        .flanger: EffectMeta(
            title: "Flanger",
            desc: "Varredura metálica no ritmo do compasso.",
            color: "#34d399",
            defaults: [
                "period_beats": .double(4.0),
                "feedback": .double(0.48),
                "mix": .double(0.55),
            ]
        ),
        .eq_kill: EffectMeta(
            title: "Corte de frequência",
            dj: "EQ Kill",
            desc: "Tira totalmente os graves, os médios ou os agudos por um trecho.",
            color: "#38bdf8",
            defaults: [
                "band": .string("low"),
                "gain": .double(0.0),
            ]
        ),
        .backspin: EffectMeta(
            title: "Giro para trás",
            dj: "Backspin",
            desc: "Gira o disco para trás cada vez mais rápido e corta o som.",
            color: "#f97316",
            defaults: [
                "speed_end": .double(5.5),
                "curve_power": .double(2.2),
                "end_fade_ratio": .double(0.18),
            ]
        ),
        .trans_gate: EffectMeta(
            title: "Picotado no ritmo",
            dj: "Trance Gate",
            desc: "Liga e desliga o volume em pulsos, no ritmo da música.",
            color: "#e879f9",
            defaults: [
                "subdivision": .double(0.25),
                "duty": .double(0.45),
                "depth": .double(0.9),
            ]
        ),
        .phaser: EffectMeta(
            title: "Phaser",
            desc: "Um giro suave que passeia pelo som no ritmo do compasso.",
            color: "#2dd4bf",
            defaults: [
                "period_beats": .double(8.0),
                "min_hz": .int(260),
                "max_hz": .int(3400),
                "feedback": .double(0.45),
                "mix": .double(0.55),
            ]
        ),
        .noise_riser: EffectMeta(
            title: "Ruído de subida",
            dj: "Noise Riser",
            desc: "Um chiado que sobe para criar tensão (ou desce como impacto).",
            color: "#f43f5e",
            defaults: [
                "mode": .string("up"),
                "start_hz": .int(280),
                "end_hz": .int(8200),
                "q": .double(2.6),
                "level": .double(0.28),
            ]
        ),
        .spiral_echo: EffectMeta(
            title: "Eco em espiral",
            dj: "Spiral Echo",
            desc: "Eco que pula de um lado para o outro e muda de tom a cada repetição.",
            color: "#c084fc",
            defaults: [
                "subdivision": .double(0.5),
                "feedback": .double(0.62),
                "wet_mix": .double(0.72),
                "pitch_ratio": .double(1.06),
                "tail_beats": .int(2),
            ]
        ),
        .bitcrush: EffectMeta(
            title: "Som granulado",
            dj: "Bitcrush",
            desc: "Deixa o som áspero e lo-fi, bom para subidas.",
            color: "#facc15",
            defaults: [
                "bits": .int(6),
                "downsample": .int(6),
                "mix": .double(0.75),
                "ramp": .bool(true),
            ]
        ),
        .slip_roll: EffectMeta(
            title: "Loop curto",
            dj: "Slip Roll",
            desc: "Repete uma fatia curta da batida e solta exatamente no tempo.",
            color: "#06b6d4",
            defaults: [
                "loop_beats": .double(0.5),
                "hpf_start_hz": .int(120),
                "hpf_end_hz": .int(1800),
            ]
        ),
        .sub_drop: EffectMeta(
            title: "Grave de impacto",
            dj: "Sub Drop",
            desc: "Um grave profundo que desce para reforçar a entrada do drop.",
            color: "#6366f1",
            defaults: [
                "start_hz": .int(92),
                "end_hz": .int(34),
                "level": .double(0.42),
                "decay_beats": .double(2.5),
            ]
        ),
    ]

    // MARK: - Curvas de Energia

    public struct EnergyArcOption: Hashable, Sendable, Identifiable {
        public let value: EnergyArc
        public let title: String
        public let desc: String
        public let curve: [Double]
        public var id: EnergyArc { value }

        public init(value: EnergyArc, title: String, desc: String, curve: [Double]) {
            self.value = value
            self.title = title
            self.desc = desc
            self.curve = curve
        }
    }

    public static let energyArcs: [EnergyArcOption] = [
        EnergyArcOption(
            value: .warmup_peak_cooldown,
            title: "Aquece, explode e desacelera",
            desc: "Começa leve, chega ao pico no meio e fecha suave.",
            curve: [0.35, 0.58, 0.92, 1.0, 0.78, 0.45]
        ),
        EnergyArcOption(
            value: .ascending,
            title: "Sempre subindo",
            desc: "A energia cresce da primeira à última música.",
            curve: [0.25, 0.42, 0.58, 0.75, 0.9, 1.0]
        ),
        EnergyArcOption(
            value: .club_peak,
            title: "Pista cheia",
            desc: "Energia alta do começo ao fim.",
            curve: [0.78, 0.9, 0.96, 1.0, 0.94, 0.88]
        ),
        EnergyArcOption(
            value: .chill,
            title: "Tranquilo",
            desc: "Progressão leve, sem picos.",
            curve: [0.42, 0.48, 0.52, 0.48, 0.42, 0.35]
        ),
        EnergyArcOption(
            value: .keep_order,
            title: "Manter a ordem",
            desc: "Usa a ordem da sua lista e só cuida das transições.",
            curve: [0.55, 0.65, 0.55, 0.7, 0.6, 0.65]
        ),
    ]

    public static func energyArcTitle(_ value: String) -> String {
        energyArcs.first(where: { $0.value.rawValue == value })?.title ?? value
    }

    public static func energyArcTitle(_ arc: EnergyArc) -> String {
        energyArcs.first(where: { $0.value == arc })?.title ?? arc.rawValue
    }

    // MARK: - Formatação de Tempo

    public static func formatTime(_ seconds: Double) -> String {
        guard seconds.isFinite, seconds >= 0 else { return "0:00" }
        let mins = Int(floor(seconds / 60.0))
        let secs = Int(floor(seconds.truncatingRemainder(dividingBy: 60.0)))
        return String(format: "%d:%02d", mins, secs)
    }

    public static func formatTimePrecise(_ seconds: Double) -> String {
        guard seconds.isFinite, seconds >= 0 else { return "0:00.0" }
        let mins = Int(floor(seconds / 60.0))
        let rem = seconds.truncatingRemainder(dividingBy: 60.0)
        let whole = Int(floor(rem))
        let tenths = Int(floor((rem - Double(whole)) * 10.0))
        return String(format: "%d:%02d.%d", mins, whole, tenths)
    }
}

// MARK: - Aliases globais compatíveis com `frontend/src/utils/music.ts`

public let CAMELOT_COLORS = MusicMetadata.camelotColors
public let CAMELOT_KEYS_MAP = MusicMetadata.camelotKeysMap
public let SECTION_META = MusicMetadata.sectionMeta
public let TRANSITION_STYLE_META = MusicMetadata.transitionStyleMeta
public let MIX_MODES = MusicMetadata.mixModes
public let CREATIVITY_LEVELS = MusicMetadata.creativityLevels
public let LOOP_MODE_LABELS = MusicMetadata.loopModeLabels
public let RAMP_LABELS = MusicMetadata.rampLabels
public let STEM_MODE_LABELS = MusicMetadata.stemModeLabels
public let EFFECT_META = MusicMetadata.effectMeta
public let ENERGY_ARCS = MusicMetadata.energyArcs

public func parseCamelotNumber(_ key: String) -> Int {
    MusicMetadata.parseCamelotNumber(key)
}

public func camelotStyle(_ key: String) -> CamelotColor {
    MusicMetadata.camelotStyle(key)
}

public func energyArcTitle(_ value: String) -> String {
    MusicMetadata.energyArcTitle(value)
}

public func formatTime(_ seconds: Double) -> String {
    MusicMetadata.formatTime(seconds)
}

public func formatTimePrecise(_ seconds: Double) -> String {
    MusicMetadata.formatTimePrecise(seconds)
}

import AppKit
import AutoMixCore
import SwiftUI

public struct ExportView: View {
    public let store: StudioStore

    @State private var format: String = "wav"
    @State private var outputPath: String = ""
    @State private var targetLufs: Double = -14.0
    @State private var truePeakDb: Double = -1.0
    @State private var includePreview: Bool = true
    @State private var copiedTracklist: Bool = false
    @State private var showDiagnosticSheet: Bool = false
    @State private var hasSyncedMasterDefaults: Bool = false

    public init(store: StudioStore) {
        self.store = store
    }

    private struct FormatOption: Identifiable {
        let id: String
        let label: String
        let spec: String
        let hint: String

        static let all: [FormatOption] = [
            FormatOption(id: "wav", label: "WAV", spec: "24-bit PCM", hint: "Sem perda, padrão de estúdio e CDJ"),
            FormatOption(id: "flac", label: "FLAC", spec: "Lossless", hint: "Sem perda com compressão leve"),
            FormatOption(id: "mp3", label: "MP3", spec: "320 kbps", hint: "Compatível com qualquer player"),
            FormatOption(id: "m4a", label: "M4A", spec: "AAC", hint: "Compacto (requer ffmpeg)"),
        ]
    }

    private var hasFfmpeg: Bool {
        store.health?.hasFfmpeg ?? false
    }

    public var body: some View {
        if let plan = store.plan, !plan.tracks.isEmpty {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    summarySection(plan: plan)

                    exportSettingsCard(plan: plan)

                    if let job = store.activeJob, job.kind == "render" {
                        renderProgressCard(job: job)
                    }

                    if let lastRender = store.lastRender {
                        renderedResultCard(render: lastRender)
                    }
                }
                .frame(maxWidth: 860, alignment: .leading)
                .padding(24)
                .frame(maxWidth: .infinity, alignment: .center)
            }
            .studioScrollEdgeEffect()
            .background(Color.studioBase)
            .onAppear { syncMasterDefaults(from: plan) }
            .onChange(of: plan.version) { _, _ in
                if !hasSyncedMasterDefaults {
                    syncMasterDefaults(from: plan)
                }
            }
            .sheet(isPresented: $showDiagnosticSheet) {
                let diagURL = store.lastRender?.diagnosticUrl.flatMap { store.api.resolveURL($0) }
                DiagnosticLightboxView(url: diagURL) {
                    showDiagnosticSheet = false
                    store.diagnosticUrl = nil
                }
            }
        } else {
            emptyStateView
        }
    }

    // MARK: - Estado Vazio

    private var emptyStateView: some View {
        ContentUnavailableView {
            Label("Nada para exportar ainda", systemImage: "square.and.arrow.up")
        } description: {
            Text("Crie o mix primeiro. Depois é só escolher o formato de masterização e exportar.")
        } actions: {
            Button {
                store.setTab(.library)
            } label: {
                Label("Ir para Músicas", systemImage: "music.note.list")
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color.studioBase)
    }

    // MARK: - Resumo Compacto

    @ViewBuilder
    private func summarySection(plan: MixPlanData) -> some View {
        HStack(alignment: .center, spacing: 12) {
            Text(
                "Gera um único arquivo contínuo com as \(plan.tracks.count) faixas (~\(MusicMetadata.formatTime(plan.estimatedDurationSec))), normalizado para \(String(format: "%.1f", targetLufs)) LUFS e true peak \(String(format: "%.1f", truePeakDb)) dBTP."
            )
            .font(.subheadline)
            .foregroundStyle(Color.studioMuted)

            Spacer(minLength: 8)

            BadgePill(format.uppercased(), color: .studioAccent)
        }
    }

    // MARK: - Configurações de Exportação

    @ViewBuilder
    private func exportSettingsCard(plan: MixPlanData) -> some View {
        VStack(alignment: .leading, spacing: 18) {
            // Seletor de Formato
            VStack(alignment: .leading, spacing: 8) {
                Text("Formato de saída")
                    .font(.headline)
                    .foregroundStyle(Color.studioFG)

                LazyVGrid(columns: [GridItem(.adaptive(minimum: 160), spacing: 8)], spacing: 8) {
                    ForEach(FormatOption.all) { option in
                        let active = format == option.id
                        let disabled = option.id == "m4a" && !hasFfmpeg

                        Button {
                            format = option.id
                        } label: {
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Text(option.label)
                                        .studioNumericFont(.callout, weight: .bold)
                                        .foregroundStyle(active ? Color.studioAccent : Color.studioFG)
                                    Spacer()
                                    Text(option.spec)
                                        .studioNumericFont(.caption2)
                                        .foregroundStyle(Color.studioSubtle)
                                }
                                Text(option.hint)
                                    .font(.caption)
                                    .foregroundStyle(Color.studioMuted)
                                    .lineLimit(2)
                                    .multilineTextAlignment(.leading)
                            }
                            .padding(12)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(
                                RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    .fill(active ? Color.studioAccentSoft : Color.studioRaised)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    .strokeBorder(active ? Color.studioAccent : Color.studioLine, lineWidth: 1)
                            )
                            .opacity(disabled ? 0.42 : 1.0)
                        }
                        .buttonStyle(.plain)
                        .disabled(disabled)
                        .accessibilityAddTraits(active ? .isSelected : [])
                    }
                }
            }

            Divider()

            // Target LUFS e True Peak dB
            HStack(alignment: .top, spacing: 20) {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("Volume-alvo (LUFS)")
                            .font(.subheadline.weight(.medium))
                            .foregroundStyle(Color.studioFG)
                        Spacer()
                        Text(String(format: "%.1f LUFS", targetLufs))
                            .studioNumericFont(.callout, weight: .semibold)
                            .foregroundStyle(Color.studioOK)
                    }
                    HStack(spacing: 8) {
                        Slider(value: $targetLufs, in: -24.0 ... -4.0, step: 0.5)
                        Stepper("Volume-alvo", value: $targetLufs, in: -24.0 ... -4.0, step: 0.5)
                            .labelsHidden()
                    }
                }
                .frame(maxWidth: .infinity)

                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("True Peak máximo (dBTP)")
                            .font(.subheadline.weight(.medium))
                            .foregroundStyle(Color.studioFG)
                        Spacer()
                        Text(String(format: "%.1f dBTP", truePeakDb))
                            .studioNumericFont(.callout, weight: .semibold)
                            .foregroundStyle(Color.studioFG)
                    }
                    HStack(spacing: 8) {
                        Slider(value: $truePeakDb, in: -6.0 ... 0.0, step: 0.1)
                        Stepper("True Peak máximo", value: $truePeakDb, in: -6.0 ... 0.0, step: 0.1)
                            .labelsHidden()
                    }
                }
                .frame(maxWidth: .infinity)
            }

            Divider()

            // Destino opcional
            VStack(alignment: .leading, spacing: 6) {
                Text("Destino do arquivo (opcional)")
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(Color.studioFG)

                HStack(spacing: 8) {
                    TextField("Pasta do projeto (renders/automix_set.\(format))", text: $outputPath)
                        .textFieldStyle(.roundedBorder)
                        .studioNumericFont(.callout)

                    if !outputPath.isEmpty {
                        Button("Limpar") {
                            outputPath = ""
                        }
                        .buttonStyle(.borderless)
                    }

                    Button {
                        Task {
                            if let picked = await NativeDialogs.saveAudioDialog(
                                defaultName: "automix_set.\(format)",
                                allowedExtensions: [format, "wav", "flac", "mp3", "m4a"]
                            ) {
                                outputPath = picked
                            }
                        }
                    } label: {
                        Label("Escolher…", systemImage: "folder")
                    }
                    .buttonStyle(.bordered)
                }
            }

            Divider()

            // Prévia das transições + gráfico PNG
            Toggle(isOn: $includePreview) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Gerar também prévia só das transições + relatório visual")
                        .font(.body.weight(.medium))
                        .foregroundStyle(Color.studioFG)
                    Text("Cria um arquivo curto costurando cada transição e um gráfico PNG com espectrogramas e curvas.")
                        .font(.caption)
                        .foregroundStyle(Color.studioSubtle)
                }
            }
            .toggleStyle(.switch)

            Divider()

            // Ação principal única à direita (trailing)
            HStack {
                Text("Formato \(format.uppercased()) · \(String(format: "%.1f LUFS", targetLufs))")
                    .studioNumericFont(.caption)
                    .foregroundStyle(Color.studioMuted)

                Spacer()

                Button {
                    let trimmed = outputPath.trimmingCharacters(in: .whitespacesAndNewlines)
                    let payload = RenderMixRequestPayload(
                        outputPath: trimmed.isEmpty ? nil : trimmed,
                        format: format,
                        includePreview: includePreview,
                        targetLufs: targetLufs,
                        truePeakDb: truePeakDb
                    )
                    Task { await store.renderMix(payload) }
                } label: {
                    HStack(spacing: 6) {
                        if store.isRendering {
                            ProgressView()
                                .controlSize(.small)
                        } else {
                            Image(systemName: "arrow.down.circle.fill")
                        }
                        Text(store.isRendering ? "Exportando Master…" : "Exportar Master")
                    }
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .disabled(store.isBusy)
            }
        }
        .padding(18)
        .studioPanel()
    }

    // MARK: - Progresso e Logs do Render

    @ViewBuilder
    private func renderProgressCard(job: JobStatus) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                HStack(spacing: 8) {
                    if job.isActive {
                        ProgressView()
                            .controlSize(.small)
                    }
                    Text(job.message.isEmpty ? "Processando masterização…" : job.message)
                        .font(.body.weight(.medium))
                        .foregroundStyle(Color.studioFG)
                }

                Spacer()

                Text("\(Int((job.progress * 100).rounded()))%")
                    .studioNumericFont(.callout, weight: .semibold)
                    .foregroundStyle(Color.studioAccent)

                if job.isActive {
                    Button {
                        Task { await store.cancelActiveJob() }
                    } label: {
                        Label(job.cancelRequested == true ? "Cancelando…" : "Cancelar", systemImage: "xmark.circle")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .tint(Color.studioBad)
                    .disabled(job.cancelRequested == true)
                }
            }

            ProgressView(value: max(0.02, min(1.0, job.progress)))

            if !job.logs.isEmpty {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 3) {
                        ForEach(Array(job.logs.enumerated()), id: \.offset) { _, line in
                            Text(line)
                                .studioNumericFont(.caption)
                                .foregroundStyle(Color.studioMuted)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                    .padding(10)
                }
                .frame(maxHeight: 110)
                .studioCard(cornerRadius: 8)
            }
        }
        .padding(16)
        .studioPanel(borderColor: Color.studioAccent.opacity(0.45))
    }

    // MARK: - Resultado Renderizado

    @ViewBuilder
    private func renderedResultCard(render: RenderResultData) -> some View {
        let masterURL = store.api.resolveURL(render.audioUrl)?.absoluteString ?? render.audioUrl
        let isPlayingMaster = store.audioEngine.playing && store.playingUrl == masterURL
        let masterPlayheadSec = store.playingUrl == masterURL ? store.audioEngine.currentTime : 0.0
        let spans: [(Double, Double)] = render.transitionSpansSec.compactMap { pair in
            guard pair.count >= 2 else { return nil }
            return (pair[0], pair[1])
        }

        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 10) {
                Text("Último arquivo exportado")
                    .font(.headline)
                    .foregroundStyle(Color.studioFG)

                BadgePill("Pronto", color: .studioOK, icon: "checkmark.circle.fill")

                Spacer()

                Button {
                    if isPlayingMaster {
                        store.audioEngine.pause()
                    } else {
                        store.playFullMix()
                    }
                } label: {
                    Label(isPlayingMaster ? "Pausar Master" : "Ouvir Master", systemImage: isPlayingMaster ? "pause.fill" : "play.fill")
                }
                .buttonStyle(.bordered)
            }

            // Waveform completo do Master com spans de transições
            if !render.waveform.amp.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    WaveformCanvasView(
                        waveform: render.waveform,
                        duration: max(0.1, render.durationSeconds),
                        currentTime: masterPlayheadSec,
                        transitionSpans: spans,
                        height: 104,
                        onSeek: { sec in
                            store.playFullMix(startSec: sec)
                        }
                    )

                    HStack {
                        Text("Clique na forma de onda para saltar para qualquer trecho do set no Player.")
                            .font(.caption)
                            .foregroundStyle(Color.studioSubtle)
                        Spacer()
                        HStack(spacing: 5) {
                            RoundedRectangle(cornerRadius: 2)
                                .fill(Color.studioFX.opacity(0.75))
                                .frame(width: 8, height: 8)
                            Text("\(spans.count) transições destacadas")
                                .studioNumericFont(.caption)
                                .foregroundStyle(Color.studioFX)
                        }
                    }
                }
            }

            // Métricas finais do Master
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 150), spacing: 8)], spacing: 8) {
                ResultMetricBox(label: "Duração", value: MusicMetadata.formatTime(render.durationSeconds), color: .studioFG)
                ResultMetricBox(label: "Loudness", value: String(format: "%.1f LUFS", render.lufs), color: .studioOK)
                ResultMetricBox(label: "True Peak", value: String(format: "%.1f dBTP", render.truePeakDb), color: .studioFG)
                ResultMetricBox(label: "Sample Rate", value: String(format: "%.1f kHz", Double(render.sr) / 1000.0), color: .studioFG)
            }

            Text(render.exportedPath)
                .studioNumericFont(.caption)
                .foregroundStyle(Color.studioMuted)
                .textSelection(.enabled)
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .studioCard(cornerRadius: 8)

            // Ações de pós-exportação
            HStack(spacing: 8) {
                if render.previewUrl != nil {
                    Button {
                        store.playTransitionsPreview()
                    } label: {
                        Label("Ouvir Prévia (transições)", systemImage: "play.circle")
                    }
                    .buttonStyle(.bordered)
                }

                if render.diagnosticUrl != nil {
                    Button {
                        store.diagnosticUrl = render.diagnosticUrl
                        showDiagnosticSheet = true
                    } label: {
                        Label("Relatório visual", systemImage: "photo")
                    }
                    .buttonStyle(.bordered)
                }

                Button {
                    _ = NativeDialogs.revealInFinder(render.exportedPath)
                } label: {
                    Label("Mostrar no Finder", systemImage: "folder")
                }
                .buttonStyle(.bordered)
            }

            // Miniatura clicável do PNG diagnóstico
            if let diagStr = render.diagnosticUrl, let diagURL = store.api.resolveURL(diagStr) {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Relatório visual (espectrogramas e curvas das transições)")
                        .font(.subheadline.weight(.medium))
                        .foregroundStyle(Color.studioMuted)

                    Button {
                        store.diagnosticUrl = diagStr
                        showDiagnosticSheet = true
                    } label: {
                        ZStack(alignment: .bottomTrailing) {
                            AsyncImage(url: diagURL) { phase in
                                switch phase {
                                case .empty:
                                    HStack {
                                        Spacer()
                                        ProgressView()
                                        Spacer()
                                    }
                                    .frame(height: 170)
                                case .success(let image):
                                    image
                                        .resizable()
                                        .aspectRatio(contentMode: .fit)
                                        .frame(maxWidth: .infinity, maxHeight: 220)
                                        .clipped()
                                case .failure:
                                    HStack(spacing: 6) {
                                        Image(systemName: "photo.badge.exclamationmark")
                                        Text("Clique para abrir relatório visual")
                                    }
                                    .font(.caption)
                                    .foregroundStyle(Color.studioWellMuted)
                                    .frame(maxWidth: .infinity, minHeight: 100)
                                @unknown default:
                                    EmptyView()
                                }
                            }
                            .background(Color.studioWell)
                            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))

                            BadgePill("Ampliar", color: .studioAccent, icon: "arrow.up.left.and.arrow.down.right")
                                .padding(8)
                        }
                    }
                    .buttonStyle(.plain)
                    .overlay(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .strokeBorder(Color.studioLineStrong, lineWidth: 1)
                    )
                }
            }

            // Tracklist com timestamps
            if let tracklist = render.tracklist, !tracklist.isEmpty {
                Divider()

                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Label("Tracklist com timestamps", systemImage: "list.bullet.rectangle")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(Color.studioFG)

                        Spacer()

                        Button {
                            let lines = tracklist.map { "\($0.timestamp) \($0.name)" }.joined(separator: "\n")
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(lines, forType: .string)
                            copiedTracklist = true
                            Task {
                                try? await Task.sleep(nanoseconds: 2_000_000_000)
                                copiedTracklist = false
                            }
                        } label: {
                            Label(copiedTracklist ? "Copiado!" : "Copiar tracklist", systemImage: copiedTracklist ? "checkmark" : "doc.on.doc")
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }

                    VStack(spacing: 0) {
                        ForEach(Array(tracklist.enumerated()), id: \.element.id) { idx, item in
                            Button {
                                store.playFullMix(startSec: item.startSec)
                            } label: {
                                HStack(spacing: 12) {
                                    Text(item.timestamp)
                                        .studioNumericFont(.caption, weight: .semibold)
                                        .foregroundStyle(Color.studioAccent)
                                        .frame(width: 56, alignment: .leading)

                                    Text(item.name)
                                        .font(.body)
                                        .foregroundStyle(Color.studioFG)
                                        .lineLimit(1)

                                    Spacer()

                                    Text(String(format: "%.1f BPM", item.bpm))
                                        .studioNumericFont(.caption)
                                        .foregroundStyle(Color.studioMuted)

                                    CamelotBadgeView(musicalKey: item.key, compact: true)
                                }
                                .padding(.horizontal, 12)
                                .padding(.vertical, 8)
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .help("Ouvir a partir de \(item.timestamp)")

                            if idx < tracklist.count - 1 {
                                Divider()
                            }
                        }
                    }
                    .studioCard(cornerRadius: 10)
                }
            }
        }
        .padding(18)
        .studioPanel()
    }

    private func syncMasterDefaults(from plan: MixPlanData) {
        targetLufs = plan.master.targetLufs
        truePeakDb = plan.master.truePeakDb
        hasSyncedMasterDefaults = true
    }
}

private struct ResultMetricBox: View {
    let label: String
    let value: String
    let color: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label)
                .font(.caption)
                .foregroundStyle(Color.studioSubtle)
            Text(value)
                .studioNumericFont(.callout, weight: .semibold)
                .foregroundStyle(color)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .frame(maxWidth: .infinity, alignment: .leading)
        .studioCard(cornerRadius: 8)
    }
}

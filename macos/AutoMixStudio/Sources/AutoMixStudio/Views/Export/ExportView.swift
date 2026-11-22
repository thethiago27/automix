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
                    headerSection(plan: plan)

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
        VStack(spacing: 16) {
            ZStack {
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .fill(Color.studioPanel)
                    .frame(width: 64, height: 64)
                    .overlay(
                        RoundedRectangle(cornerRadius: 18, style: .continuous)
                            .strokeBorder(Color.studioLineStrong, lineWidth: 1)
                    )
                Image(systemName: "waveform.badge.plus")
                    .font(.system(size: 26, weight: .semibold))
                    .foregroundStyle(Color.studioAccent)
            }

            Text("Nada para exportar ainda")
                .font(.system(size: 20, weight: .semibold))
                .foregroundStyle(Color.studioFG)

            Text("Crie o mix primeiro. Depois é só escolher o formato de masterização e exportar.")
                .font(.system(size: 13.5))
                .foregroundStyle(Color.studioMuted)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 420)

            Button {
                store.setTab(.library)
            } label: {
                Label("Criar o mix", systemImage: "arrow.right")
            }
            .buttonStyle(StudioButtonStyle(variant: .primary, size: .lg))
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(32)
        .background(Color.studioBase)
    }

    // MARK: - Cabeçalho

    @ViewBuilder
    private func headerSection(plan: MixPlanData) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("MASTERIZAÇÃO & RENDER")
                .studioMono(size: 10.5, weight: .bold)
                .foregroundStyle(Color.studioAccent)

            Text("Exportar Master")
                .font(.system(size: 20, weight: .semibold))
                .foregroundStyle(Color.studioFG)

            Text(
                "Gera um único arquivo contínuo com as \(plan.tracks.count) faixas (~\(MusicMetadata.formatTime(plan.estimatedDurationSec))), normalizado para \(String(format: "%.1f", targetLufs)) LUFS e true peak \(String(format: "%.1f", truePeakDb)) dBTP."
            )
            .font(.system(size: 13))
            .foregroundStyle(Color.studioMuted)
        }
    }

    // MARK: - Formulário de Exportação

    @ViewBuilder
    private func exportSettingsCard(plan: MixPlanData) -> some View {
        VStack(alignment: .leading, spacing: 18) {
            // Seletor de Formato
            VStack(alignment: .leading, spacing: 8) {
                Text("Formato de saída")
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(Color.studioMuted)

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
                                        .studioMono(size: 14, weight: .bold)
                                        .foregroundStyle(active ? Color.studioAccent : Color.studioFG)
                                    Spacer()
                                    Text(option.spec)
                                        .studioMono(size: 10)
                                        .foregroundStyle(Color.studioSubtle)
                                }
                                Text(option.hint)
                                    .font(.system(size: 11))
                                    .foregroundStyle(Color.studioMuted)
                                    .lineLimit(2)
                            }
                            .padding(12)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(
                                RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    .fill(active ? Color.studioAccentSoft : Color.studioWell.opacity(0.75))
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    .strokeBorder(active ? Color.studioAccent.opacity(0.65) : Color.studioLine, lineWidth: 1)
                            )
                            .opacity(disabled ? 0.35 : 1.0)
                        }
                        .buttonStyle(.plain)
                        .disabled(disabled)
                    }
                }
            }

            // Target LUFS e True Peak dB
            HStack(alignment: .top, spacing: 20) {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("Volume-alvo (LUFS)")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(Color.studioMuted)
                        Spacer()
                        Text(String(format: "%.1f LUFS", targetLufs))
                            .studioMono(size: 12, weight: .semibold)
                            .foregroundStyle(Color.studioOK)
                    }
                    HStack(spacing: 8) {
                        Slider(value: $targetLufs, in: -24.0 ... -4.0, step: 0.5)
                            .tint(.studioAccent)
                        Stepper("", value: $targetLufs, in: -24.0 ... -4.0, step: 0.5)
                            .labelsHidden()
                    }
                }
                .frame(maxWidth: .infinity)

                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("True Peak máximo (dBTP)")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(Color.studioMuted)
                        Spacer()
                        Text(String(format: "%.1f dBTP", truePeakDb))
                            .studioMono(size: 12, weight: .semibold)
                            .foregroundStyle(Color.studioFG)
                    }
                    HStack(spacing: 8) {
                        Slider(value: $truePeakDb, in: -6.0 ... 0.0, step: 0.1)
                            .tint(.studioAccent)
                        Stepper("", value: $truePeakDb, in: -6.0 ... 0.0, step: 0.1)
                            .labelsHidden()
                    }
                }
                .frame(maxWidth: .infinity)
            }

            // Destino opcional
            VStack(alignment: .leading, spacing: 6) {
                Text("Destino do arquivo (opcional)")
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(Color.studioMuted)

                HStack(spacing: 8) {
                    TextField("Pasta do projeto (renders/automix_set.\(format))", text: $outputPath)
                        .textFieldStyle(.plain)
                        .studioMono(size: 12)
                        .foregroundStyle(Color.studioFG)
                        .studioFieldChrome()

                    if !outputPath.isEmpty {
                        Button("Limpar") {
                            outputPath = ""
                        }
                        .buttonStyle(StudioButtonStyle(variant: .ghost, size: .md))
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
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .md))
                }
            }

            Divider().background(Color.studioLine)

            // Prévia das transições + gráfico PNG
            Toggle(isOn: $includePreview) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Gerar também prévia só das transições + relatório visual")
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(Color.studioFG)
                    Text("Cria um arquivo curto costurando cada transição e um gráfico PNG com espectrogramas e curvas.")
                        .font(.system(size: 11.5))
                        .foregroundStyle(Color.studioSubtle)
                }
            }
            .toggleStyle(.switch)

            // Botão principal de renderização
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
                HStack(spacing: 8) {
                    if store.isRendering {
                        ProgressView()
                            .controlSize(.small)
                    } else {
                        Image(systemName: "arrow.down.circle.fill")
                    }
                    Text(store.isRendering ? "Renderizando Set Masterizado…" : "Renderizar Set Masterizado (\(format.uppercased()))")
                }
                .frame(maxWidth: .infinity)
            }
            .buttonStyle(StudioButtonStyle(variant: .primary, size: .lg))
            .disabled(store.isBusy)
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
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(Color.studioFG)
                }

                Spacer()

                Text("\(Int((job.progress * 100).rounded()))%")
                    .studioMono(size: 12, weight: .semibold)
                    .foregroundStyle(Color.studioAccent)

                if job.isActive {
                    Button {
                        Task { await store.cancelActiveJob() }
                    } label: {
                        Label(job.cancelRequested == true ? "Cancelando…" : "Cancelar", systemImage: "xmark.circle")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .danger, size: .sm))
                    .disabled(job.cancelRequested == true)
                }
            }

            ProgressView(value: max(0.02, min(1.0, job.progress)))
                .tint(.studioAccent)

            if !job.logs.isEmpty {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 3) {
                        ForEach(Array(job.logs.enumerated()), id: \.offset) { _, line in
                            Text(line)
                                .studioMono(size: 10.5)
                                .foregroundStyle(Color.studioMuted)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                    .padding(8)
                }
                .frame(maxHeight: 110)
                .studioWell(cornerRadius: 8)
            }
        }
        .padding(14)
        .studioPanel(borderColor: Color.studioAccent.opacity(0.4))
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
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("MASTER PRONTO")
                        .studioMono(size: 10, weight: .bold)
                        .foregroundStyle(Color.studioOK)
                    Text("Último arquivo exportado")
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(Color.studioFG)
                }

                Spacer()

                Button {
                    if isPlayingMaster {
                        store.audioEngine.pause()
                    } else {
                        store.playFullMix()
                    }
                } label: {
                    Label(isPlayingMaster ? "Pausar master" : "Ouvir Master", systemImage: isPlayingMaster ? "pause.fill" : "play.fill")
                }
                .buttonStyle(StudioButtonStyle(variant: .primary, size: .md))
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
                            .font(.system(size: 11))
                            .foregroundStyle(Color.studioSubtle)
                        Spacer()
                        HStack(spacing: 5) {
                            RoundedRectangle(cornerRadius: 2)
                                .fill(Color.studioFX.opacity(0.75))
                                .frame(width: 8, height: 8)
                            Text("\(spans.count) transições destacadas")
                                .studioMono(size: 11)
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
                .studioMono(size: 11.5)
                .foregroundStyle(Color.studioMuted)
                .textSelection(.enabled)
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .studioWell(cornerRadius: 8)

            // Ações de pós-exportação
            HStack(spacing: 8) {
                if render.previewUrl != nil {
                    Button {
                        store.playTransitionsPreview()
                    } label: {
                        Label("Ouvir Prévia (transições)", systemImage: "play.circle")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .md))
                }

                if render.diagnosticUrl != nil {
                    Button {
                        store.diagnosticUrl = render.diagnosticUrl
                        showDiagnosticSheet = true
                    } label: {
                        Label("Relatório visual", systemImage: "photo")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .md))
                }

                Button {
                    _ = NativeDialogs.revealInFinder(render.exportedPath)
                } label: {
                    Label("Mostrar no Finder", systemImage: "folder")
                }
                .buttonStyle(StudioButtonStyle(variant: .ghost, size: .md))
            }

            // Miniatura clicável do PNG diagnóstico
            if let diagStr = render.diagnosticUrl, let diagURL = store.api.resolveURL(diagStr) {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Relatório visual (espectrogramas & curvas das transições)")
                        .font(.system(size: 12, weight: .medium))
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
                                    .font(.system(size: 12))
                                    .foregroundStyle(Color.studioMuted)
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
                Divider().background(Color.studioLine)

                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Label("Tracklist com timestamps", systemImage: "list.bullet.rectangle")
                            .font(.system(size: 13, weight: .semibold))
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
                        .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
                    }

                    VStack(spacing: 0) {
                        ForEach(Array(tracklist.enumerated()), id: \.element.id) { idx, item in
                            Button {
                                store.playFullMix(startSec: item.startSec)
                            } label: {
                                HStack(spacing: 12) {
                                    Text(item.timestamp)
                                        .studioMono(size: 12, weight: .semibold)
                                        .foregroundStyle(Color.studioAccent)
                                        .frame(width: 56, alignment: .leading)

                                    Text(item.name)
                                        .font(.system(size: 13))
                                        .foregroundStyle(Color.studioFG)
                                        .lineLimit(1)

                                    Spacer()

                                    Text(String(format: "%.1f BPM", item.bpm))
                                        .studioMono(size: 11)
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
                                Divider().background(Color.studioLine)
                            }
                        }
                    }
                    .studioWell(cornerRadius: 10)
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
            Text(label.uppercased())
                .studioMono(size: 9.5, weight: .medium)
                .foregroundStyle(Color.studioSubtle)
            Text(value)
                .studioMono(size: 14, weight: .semibold)
                .foregroundStyle(color)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .frame(maxWidth: .infinity, alignment: .leading)
        .studioWell(cornerRadius: 8)
    }
}

import AutoMixCore
import SwiftUI

/// Janela nativa de Ajustes (⌘,) do AutoMix Studio no macOS:
/// Aparência (Sistema / Escuro / Claro), Dock de transporte compacto e diagnóstico do motor local.
public struct SettingsView: View {
    @Bindable private var store: StudioStore
    @AppStorage("automix.appearance") private var appearance: StudioAppearance = .system
    @AppStorage("automix.djDockCompact") private var djDockCompact = false

    public init(store: StudioStore) {
        self.store = store
    }

    private var isReconnecting: Bool {
        store.isHydrating || store.backendManager.isStarting
    }

    private var connectionStatusLabel: String {
        if store.backendConnected {
            return "Conectado"
        }
        if isReconnecting {
            return "Conectando…"
        }
        return "Desconectado"
    }

    private var connectionStatusColor: Color {
        if store.backendConnected {
            return .studioOK
        }
        if isReconnecting {
            return .studioWarn
        }
        return .studioBad
    }

    public var body: some View {
        Group {
            if #available(macOS 15.0, *) {
                TabView {
                    Tab("Aparência", systemImage: "paintbrush") {
                        appearanceTab
                    }

                    Tab("Motor & Sistema", systemImage: "cpu") {
                        systemTab
                    }
                }
            } else {
                TabView {
                    appearanceTab
                        .tabItem {
                            Label("Aparência", systemImage: "paintbrush")
                        }

                    systemTab
                        .tabItem {
                            Label("Motor & Sistema", systemImage: "cpu")
                        }
                }
            }
        }
        .frame(width: 460, height: 340)
    }

    // MARK: - Aparência

    private var appearanceTab: some View {
        Form {
            Section {
                Picker("Aparência", selection: $appearance) {
                    ForEach(StudioAppearance.allCases) { mode in
                        Text(mode.displayName).tag(mode)
                    }
                }
                .pickerStyle(.segmented)

                Text("No modo Sistema, o AutoMix Studio acompanha automaticamente o tema do macOS.")
                    .font(.caption)
                    .foregroundStyle(Color.studioMuted)
            } header: {
                Text("Tema da Interface")
                    .font(.headline)
            }

            Section {
                Toggle("Console DJ compacto", isOn: $djDockCompact)

                Text("Exibe apenas os controles essenciais de transporte na barra inferior.")
                    .font(.caption)
                    .foregroundStyle(Color.studioMuted)
            } header: {
                Text("Dock de Transporte")
                    .font(.headline)
            }
        }
        .formStyle(.grouped)
    }

    // MARK: - Motor & Sistema

    private var systemTab: some View {
        Form {
            Section {
                LabeledContent("Conexão") {
                    HStack(spacing: 6) {
                        Circle()
                            .fill(connectionStatusColor)
                            .frame(width: 8, height: 8)
                        Text(connectionStatusLabel)
                            .font(.subheadline)
                            .foregroundStyle(Color.studioFG)
                    }
                }

                LabeledContent("Processamento") {
                    if let device = store.health?.device, !device.isEmpty {
                        let normalized = device.uppercased()
                        Text(normalized)
                            .studioNumericFont(.subheadline, weight: .semibold)
                            .foregroundStyle(normalized == "MPS" ? Color.studioOK : Color.studioFG)
                    } else {
                        Text("—")
                            .font(.subheadline)
                            .foregroundStyle(Color.studioMuted)
                    }
                }

                LabeledContent("FFmpeg") {
                    if let health = store.health {
                        Label(
                            health.hasFfmpeg ? "Disponível" : "Ausente",
                            systemImage: health.hasFfmpeg ? "checkmark.circle.fill" : "exclamationmark.triangle.fill"
                        )
                        .font(.subheadline)
                        .foregroundStyle(health.hasFfmpeg ? Color.studioOK : Color.studioWarn)
                    } else {
                        Text("—")
                            .font(.subheadline)
                            .foregroundStyle(Color.studioMuted)
                    }
                }

                if let version = store.health?.version, !version.isEmpty {
                    LabeledContent("Versão") {
                        Text(version)
                            .studioNumericFont(.subheadline)
                            .foregroundStyle(Color.studioMuted)
                    }
                }

                HStack {
                    Spacer()
                    Button {
                        Task { await store.bootstrap() }
                    } label: {
                        Label(
                            isReconnecting ? "Reconectando…" : "Reconectar Motor",
                            systemImage: "arrow.clockwise"
                        )
                    }
                    .buttonStyle(.bordered)
                    .disabled(isReconnecting)
                }
            } header: {
                Text("Motor AutoMix")
                    .font(.headline)
            }

            Section {
                LabeledContent("Nome") {
                    Text(store.project?.name ?? "Nenhum projeto aberto")
                        .font(.subheadline.weight(.medium))
                        .foregroundStyle(store.project != nil ? Color.studioFG : Color.studioMuted)
                }

                LabeledContent("Caminho") {
                    Text(store.project?.path ?? "—")
                        .studioNumericFont(.caption)
                        .foregroundStyle(Color.studioMuted)
                        .lineLimit(2)
                        .truncationMode(.middle)
                        .multilineTextAlignment(.trailing)
                        .textSelection(.enabled)
                }
            } header: {
                Text("Projeto Ativo")
                    .font(.headline)
            }
        }
        .formStyle(.grouped)
    }
}

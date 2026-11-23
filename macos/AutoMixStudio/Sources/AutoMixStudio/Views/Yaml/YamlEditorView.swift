import AppKit
import AutoMixCore
import SwiftUI

/// Editor monoespaçado do roteiro `mix.yaml` sincronizado com o plano ativo,
/// com detecção de modificações, exibição de erro de validação, copiar e I/O nativo.
public struct YamlEditorView: View {
    public let store: StudioStore

    @State private var text: String = ""
    @State private var dirty: Bool = false
    @State private var applying: Bool = false
    @State private var copied: Bool = false
    @State private var validationError: String?

    public init(store: StudioStore) {
        self.store = store
    }

    private var lineCount: Int {
        text.isEmpty ? 0 : text.components(separatedBy: .newlines).count
    }

    public var body: some View {
        Group {
            if store.plan == nil && text.isEmpty {
                emptyStateView
            } else {
                editorContent
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color.studioBase)
        .onAppear {
            syncFromPlan()
        }
        .onChange(of: store.plan?.yaml) { _, newYaml in
            text = newYaml ?? ""
            dirty = false
            validationError = nil
        }
    }

    // MARK: - Empty State

    private var emptyStateView: some View {
        ContentUnavailableView {
            Label("Nenhum mix aberto", systemImage: "curlybraces")
        } description: {
            Text("O mix.yaml é o roteiro do mix em texto: ordem, pontos de entrada e saída, transições e efeitos. Crie um mix ou abra um arquivo existente.")
        } actions: {
            Button {
                Task { await openYamlFile() }
            } label: {
                Label("Abrir Arquivo…", systemImage: "folder")
            }
            .buttonStyle(.bordered)
            .controlSize(.large)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: - Editor Principal

    private var editorContent: some View {
        VStack(alignment: .leading, spacing: 14) {
            headerBar

            if let displayedError = validationError ?? store.errorMessage {
                errorBanner(displayedError)
            }

            VStack(spacing: 0) {
                TextEditor(text: Binding(
                    get: { text },
                    set: { next in
                        text = next
                        dirty = (next != (store.plan?.yaml ?? ""))
                        if validationError != nil {
                            validationError = nil
                        }
                        if store.errorMessage != nil {
                            store.clearError()
                        }
                    }
                ))
                .font(.callout.monospaced())
                .foregroundStyle(Color.studioFG)
                .scrollContentBackground(.hidden)
                .autocorrectionDisabled(true)
                .padding(12)
                .background(Color.studioEditorBackground)

                Divider()

                statusFooter
            }
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .studioPanel()
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .padding(24)
        .frame(maxWidth: 1220)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var headerBar: some View {
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    if let path = store.plan?.planPath, !path.isEmpty {
                        Text(path)
                            .studioNumericFont(.caption)
                            .foregroundStyle(Color.studioMuted)
                            .textSelection(.enabled)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    } else {
                        Text("O roteiro do mix em texto. Edite e aplique para atualizar o mix.")
                            .font(.subheadline)
                            .foregroundStyle(Color.studioMuted)
                    }

                    if dirty {
                        BadgePill("Modificado", color: .studioWarn, icon: "pencil")
                    } else if store.plan != nil {
                        BadgePill("Sincronizado", color: .studioOK, icon: "checkmark.circle.fill")
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            HStack(spacing: 8) {
                Button {
                    Task { await openYamlFile() }
                } label: {
                    Label("Abrir…", systemImage: "folder")
                }
                .buttonStyle(.bordered)
                .help("Abrir arquivo mix.yaml…")

                Button {
                    reloadFromPlan()
                } label: {
                    Label("Reverter", systemImage: "arrow.counterclockwise")
                }
                .buttonStyle(.bordered)
                .disabled(!dirty || store.plan == nil)
                .help("Recarregar YAML a partir do plano atual")

                Button {
                    copyToPasteboard()
                } label: {
                    Label(copied ? "Copiado" : "Copiar", systemImage: copied ? "checkmark" : "doc.on.doc")
                }
                .buttonStyle(.bordered)
                .disabled(text.isEmpty)

                Button {
                    Task { await saveYamlFile() }
                } label: {
                    Label("Salvar…", systemImage: "square.and.arrow.down")
                }
                .buttonStyle(.bordered)
                .disabled(store.plan == nil)
                .help("Salvar cópia do roteiro mix.yaml…")

                Button {
                    Task { await applyYaml() }
                } label: {
                    HStack(spacing: 6) {
                        if applying {
                            ProgressView()
                                .controlSize(.small)
                        }
                        Text(applying ? "Validando…" : "Aplicar")
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(!dirty || applying)
            }
        }
    }

    private func errorBanner(_ message: String) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.subheadline)
                .foregroundStyle(Color.studioBad)
                .padding(.top, 1)

            Text(message)
                .font(.subheadline)
                .foregroundStyle(Color.studioFG)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)

            Button {
                validationError = nil
                store.clearError()
            } label: {
                Image(systemName: "xmark")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Color.studioMuted)
            }
            .buttonStyle(.borderless)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(Color.studioBad.opacity(0.12))
                .overlay(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .strokeBorder(Color.studioBad.opacity(0.38), lineWidth: 1)
                )
        )
    }

    private var statusFooter: some View {
        HStack(spacing: 12) {
            if dirty {
                Text("Alterações não aplicadas. Clique em “Aplicar” para atualizar o mix.")
                    .font(.caption)
                    .foregroundStyle(Color.studioWarn)
            } else {
                Text("YAML pronto para edição. As alterações são validadas com proteção contra conflito (If-Match).")
                    .font(.caption)
                    .foregroundStyle(Color.studioSubtle)
            }

            Spacer()

            Text("\(lineCount) linhas · \(text.count) caracteres")
                .studioNumericFont(.caption)
                .foregroundStyle(Color.studioSubtle)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .background(Color.studioPanel)
    }

    // MARK: - Ações

    private func syncFromPlan() {
        text = store.plan?.yaml ?? ""
        dirty = false
        validationError = nil
    }

    private func reloadFromPlan() {
        syncFromPlan()
        store.clearError()
        store.pushToast("YAML recarregado a partir do plano atual")
    }

    private func applyYaml() async {
        applying = true
        validationError = nil
        defer { applying = false }

        let ok = await store.updateYaml(text)
        if ok {
            dirty = false
        } else {
            validationError = store.errorMessage ?? "mix.yaml inválido"
        }
    }

    private func openYamlFile() async {
        guard let path = await NativeDialogs.pickMixPlan() else { return }
        validationError = nil
        await store.loadPlan(path: path)
        syncFromPlan()
    }

    private func saveYamlFile() async {
        guard let dest = await NativeDialogs.saveMixPlanDialog(defaultName: "mix.yaml") else { return }
        await store.savePlan(path: dest)
    }

    private func copyToPasteboard() {
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setString(text, forType: .string)
        copied = true
        Task {
            try? await Task.sleep(nanoseconds: 1_600_000_000)
            copied = false
        }
    }
}

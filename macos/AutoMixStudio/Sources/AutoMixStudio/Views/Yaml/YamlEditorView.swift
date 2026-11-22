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
        VStack(spacing: 18) {
            ZStack {
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .fill(Color.studioRaised)
                    .frame(width: 58, height: 58)
                    .overlay(
                        RoundedRectangle(cornerRadius: 16, style: .continuous)
                            .strokeBorder(Color.studioLine, lineWidth: 1)
                    )
                Image(systemName: "curlybraces")
                    .font(.system(size: 24, weight: .semibold))
                    .foregroundStyle(Color.studioAccent)
            }

            VStack(spacing: 6) {
                Text("Nenhum mix aberto")
                    .font(.system(size: 20, weight: .semibold))
                    .foregroundStyle(Color.studioFG)
                Text("O mix.yaml é o roteiro do mix em texto: ordem, pontos de entrada e saída, transições e efeitos. Crie um mix ou abra um arquivo existente.")
                    .font(.system(size: 13.5))
                    .foregroundStyle(Color.studioMuted)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 460)
            }

            Button {
                Task { await openYamlFile() }
            } label: {
                Label("Abrir Arquivo...", systemImage: "folder")
            }
            .buttonStyle(StudioButtonStyle(variant: .secondary, size: .lg))
        }
        .padding(32)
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
                .font(.system(size: 12.5, design: .monospaced))
                .foregroundStyle(Color.studioFG.opacity(0.92))
                .scrollContentBackground(.hidden)
                .autocorrectionDisabled(true)
                .padding(12)
                .background(Color.studioWell)

                Divider().overlay(Color.studioLine)

                statusFooter
            }
            .studioPanel()
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .padding(24)
        .frame(maxWidth: 1220)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var headerBar: some View {
        HStack(alignment: .bottom, spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text("SET BLUEPRINT")
                    .studioMono(size: 10, weight: .bold)
                    .tracking(1.4)
                    .foregroundStyle(Color.studioAccent)

                HStack(spacing: 8) {
                    Text("mix.yaml")
                        .font(.system(size: 20, weight: .semibold))
                        .foregroundStyle(Color.studioFG)

                    if dirty {
                        BadgePill("Modificado", color: .studioWarn, icon: "pencil")
                    } else if store.plan != nil {
                        BadgePill("Sincronizado", color: .studioOK, icon: "checkmark.circle.fill")
                    }
                }

                if let path = store.plan?.planPath, !path.isEmpty {
                    Text(path)
                        .studioMono(size: 11.5)
                        .foregroundStyle(Color.studioMuted)
                        .textSelection(.enabled)
                        .lineLimit(1)
                        .truncationMode(.middle)
                } else {
                    Text("O roteiro do mix em texto. Edite e aplique para atualizar o mix.")
                        .font(.system(size: 13))
                        .foregroundStyle(Color.studioMuted)
                }
            }

            Spacer()

            HStack(spacing: 8) {
                Button {
                    Task { await openYamlFile() }
                } label: {
                    Label("Abrir Arquivo...", systemImage: "folder")
                }
                .buttonStyle(StudioButtonStyle(variant: .ghost))

                Button {
                    reloadFromPlan()
                } label: {
                    Label("Recarregar do Plano", systemImage: "arrow.counterclockwise")
                }
                .buttonStyle(StudioButtonStyle(variant: .ghost))
                .disabled(!dirty || store.plan == nil)

                Button {
                    copyToPasteboard()
                } label: {
                    Label(copied ? "Copiado" : "Copiar", systemImage: copied ? "checkmark" : "doc.on.doc")
                }
                .buttonStyle(StudioButtonStyle(variant: .ghost))
                .disabled(text.isEmpty)

                Button {
                    Task { await saveYamlFile() }
                } label: {
                    Label("Salvar Como...", systemImage: "square.and.arrow.down")
                }
                .buttonStyle(StudioButtonStyle(variant: .secondary))
                .disabled(store.plan == nil)

                Button {
                    Task { await applyYaml() }
                } label: {
                    HStack(spacing: 6) {
                        if applying {
                            ProgressView()
                                .controlSize(.small)
                        }
                        Text(applying ? "Validando…" : "Aplicar YAML")
                    }
                }
                .buttonStyle(StudioButtonStyle(variant: .primary))
                .disabled(!dirty || applying)
            }
        }
    }

    private func errorBanner(_ message: String) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.system(size: 13))
                .foregroundStyle(Color.studioBad)
                .padding(.top, 1)

            Text(message)
                .font(.system(size: 12.5))
                .foregroundStyle(Color.studioFG)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)

            Button {
                validationError = nil
                store.clearError()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(Color.studioMuted)
            }
            .buttonStyle(.plain)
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
                Text("Alterações não aplicadas. Clique em “Aplicar YAML” para atualizar o mix.")
                    .font(.system(size: 12))
                    .foregroundStyle(Color.studioWarn)
            } else {
                Text("YAML pronto para edição. As alterações são validadas com proteção contra conflito (If-Match).")
                    .font(.system(size: 12))
                    .foregroundStyle(Color.studioSubtle)
            }

            Spacer()

            Text("\(lineCount) linhas · \(text.count) caracteres")
                .studioMono(size: 11)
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

import AutoMixCore
import SwiftUI

/// Folha de gerenciamento de projetos (paridade completa com `ProjectsModal.tsx`).
public struct ProjectsSheetView: View {
    @Bindable private var store: StudioStore
    @Environment(\.dismiss) private var dismiss

    @State private var creating = false
    @State private var newName = ""
    @State private var newDesc = ""
    @State private var newDir = ""
    @State private var submitting = false

    @State private var searchQuery = ""
    @State private var editingId: String?
    @State private var editName = ""
    @State private var editDesc = ""
    @State private var confirmDeleteId: String?

    public init(store: StudioStore) {
        self.store = store
    }

    private var filteredProjects: [ProjectSummary] {
        let q = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return store.projects }
        return store.projects.filter {
            $0.name.lowercased().contains(q)
                || $0.description.lowercased().contains(q)
                || $0.path.lowercased().contains(q)
        }
    }

    public var body: some View {
        VStack(spacing: 0) {
            // Cabeçalho nativo
            HStack(alignment: .center, spacing: 12) {
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 8) {
                        Text("Projetos")
                            .font(.title2.weight(.semibold))
                            .foregroundStyle(Color.studioFG)
                        BadgePill("\(store.projects.count)", color: .studioMuted)
                    }

                    Text("Cada projeto salva automaticamente suas músicas, mix, revisões da IA e arquivos exportados.")
                        .font(.subheadline)
                        .foregroundStyle(Color.studioMuted)
                }

                Spacer()

                HStack(spacing: 8) {
                    Button {
                        Task {
                            let ok = await store.pickAndOpenProjectFolder()
                            if ok { dismiss() }
                        }
                    } label: {
                        Label("Abrir pasta…", systemImage: "folder")
                    }
                    .buttonStyle(.bordered)
                    .disabled(store.isBusy || submitting)

                    if creating {
                        Button {
                            creating = false
                        } label: {
                            Label("Novo projeto", systemImage: "plus")
                        }
                        .buttonStyle(.bordered)
                        .disabled(store.isBusy || submitting)
                    } else {
                        Button {
                            creating = true
                        } label: {
                            Label("Novo projeto", systemImage: "plus")
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(store.isBusy || submitting)
                    }
                }
            }
            .padding(.horizontal, 20)
            .padding(.top, 18)
            .padding(.bottom, 14)

            Divider()

            if store.projects.count >= 4 {
                HStack(spacing: 8) {
                    Image(systemName: "magnifyingglass")
                        .foregroundStyle(Color.studioMuted)

                    TextField(
                        "Buscar projeto",
                        text: $searchQuery,
                        prompt: Text("Buscar projeto por nome, nota ou pasta…")
                    )
                    .textFieldStyle(.roundedBorder)

                    if !searchQuery.isEmpty {
                        Button {
                            searchQuery = ""
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(Color.studioMuted)
                        }
                        .buttonStyle(.borderless)
                        .help("Limpar busca")
                    }
                }
                .padding(.horizontal, 20)
                .padding(.vertical, 10)

                Divider()
            }

            // Conteúdo principal
            if filteredProjects.isEmpty && !creating {
                if !searchQuery.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    ContentUnavailableView.search(text: searchQuery)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    ContentUnavailableView(
                        "Nenhum projeto disponível",
                        systemImage: "folder",
                        description: Text("Crie um novo projeto ou abra uma pasta existente para começar.")
                    )
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            } else {
                Form {
                    if store.isBusy {
                        Section {
                            Label(
                                "Aguarde a tarefa atual terminar para trocar, criar ou remover projetos.",
                                systemImage: "exclamationmark.triangle.fill"
                            )
                            .font(.callout)
                            .foregroundStyle(Color.studioWarn)
                        }
                    }

                    if creating {
                        createProjectSection
                    }

                    if filteredProjects.isEmpty {
                        Section("Projetos") {
                            ContentUnavailableView.search(text: searchQuery)
                                .frame(maxWidth: .infinity, minHeight: 160)
                        }
                    } else {
                        Section("Projetos (\(filteredProjects.count))") {
                            ForEach(filteredProjects) { project in
                                projectRow(project)
                            }
                        }
                    }
                }
                .formStyle(.grouped)
                .studioScrollEdgeEffect()
            }

            Divider()

            // Rodapé padrão macOS
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Workspace: \(store.studioRoot ?? "~/.automix")")
                        .studioNumericFont(.caption)
                        .foregroundStyle(Color.studioMuted)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .textSelection(.enabled)
                    Text("Modelos de IA e revisões são compartilhados entre projetos.")
                        .font(.caption2)
                        .foregroundStyle(Color.studioSubtle)
                }

                Spacer()

                if creating {
                    Button("Concluído") {
                        dismiss()
                    }
                    .buttonStyle(.bordered)
                    .keyboardShortcut(.cancelAction)
                } else {
                    Button("Concluído") {
                        dismiss()
                    }
                    .buttonStyle(.borderedProminent)
                    .keyboardShortcut(.cancelAction)
                }
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 12)
        }
        .frame(width: 740, height: 640)
        .onAppear {
            creating = store.projectsStartCreating
            newName = ""
            newDesc = ""
            newDir = ""
            editingId = nil
            confirmDeleteId = nil
            searchQuery = ""
        }
    }

    // MARK: - Novo Projeto

    private var createProjectSection: some View {
        Section("Novo projeto") {
            TextField(
                "Nome do projeto",
                text: $newName,
                prompt: Text("Ex.: Sunset Rooftop Set")
            )
            .textFieldStyle(.roundedBorder)

            TextField(
                "Notas (opcional)",
                text: $newDesc,
                prompt: Text("Ex.: House 124 BPM, abertura de festa")
            )
            .textFieldStyle(.roundedBorder)

            LabeledContent("Pasta (opcional)") {
                HStack(spacing: 8) {
                    TextField(
                        "Pasta do projeto",
                        text: $newDir,
                        prompt: Text(
                            store.studioRoot.map { "Padrão: \($0)/projects/…" }
                                ?? "Padrão: pasta de projetos do AutoMix"
                        )
                    )
                    .labelsHidden()
                    .textFieldStyle(.roundedBorder)
                    .studioNumericFont(.caption)

                    Button {
                        Task {
                            if let picked = await NativeDialogs.pickProjectFolder() {
                                newDir = picked
                            }
                        }
                    } label: {
                        Label("Escolher…", systemImage: "folder.badge.plus")
                    }
                    .buttonStyle(.bordered)
                }
            }

            Text("Deixe em branco para criar automaticamente no workspace do AutoMix.")
                .font(.caption)
                .foregroundStyle(Color.studioSubtle)

            HStack {
                Spacer()

                Button("Cancelar") {
                    creating = false
                }
                .buttonStyle(.bordered)

                Button {
                    Task { await submitCreate() }
                } label: {
                    Label("Criar e abrir", systemImage: "plus")
                }
                .buttonStyle(.borderedProminent)
                .disabled(newName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || store.isBusy || submitting)
            }
        }
    }

    // MARK: - Linha do Projeto

    @ViewBuilder
    private func projectRow(_ project: ProjectSummary) -> some View {
        let isEditing = editingId == project.id
        let isConfirmingDelete = confirmDeleteId == project.id

        VStack(alignment: .leading, spacing: 10) {
            if isEditing {
                LabeledContent("Nome") {
                    TextField(
                        "Nome do projeto",
                        text: $editName,
                        prompt: Text("Nome do projeto")
                    )
                    .labelsHidden()
                    .textFieldStyle(.roundedBorder)
                }

                LabeledContent("Notas") {
                    TextField(
                        "Notas",
                        text: $editDesc,
                        prompt: Text("Notas opcionais…")
                    )
                    .labelsHidden()
                    .textFieldStyle(.roundedBorder)
                }

                HStack {
                    Spacer()

                    Button("Cancelar") {
                        editingId = nil
                    }
                    .buttonStyle(.bordered)

                    Button {
                        Task { await commitEdit(project) }
                    } label: {
                        Label("Salvar", systemImage: "checkmark")
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(editName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || submitting)
                }
            } else {
                HStack(alignment: .top, spacing: 12) {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: 8) {
                            Image(systemName: "opticaldisc")
                                .foregroundStyle(project.isActive ? Color.studioAccent : Color.studioMuted)

                            Text(project.name)
                                .font(.headline)
                                .foregroundStyle(Color.studioFG)

                            if project.isActive {
                                BadgePill("Ativo", color: .studioAccent)
                            }
                            if !project.isManaged {
                                BadgePill("Pasta externa", color: .studioSubtle)
                            }
                            if !project.exists {
                                BadgePill("Pasta não encontrada", color: .studioBad)
                            }
                        }

                        if !project.description.isEmpty {
                            Text(project.description)
                                .font(.subheadline)
                                .foregroundStyle(Color.studioMuted)
                                .lineLimit(1)
                        }

                        HStack(spacing: 8) {
                            Text(
                                project.trackCount == 0
                                    ? "Vazio"
                                    : (project.trackCount == 1 ? "1 música" : "\(project.trackCount) músicas")
                            )
                            .foregroundStyle(project.trackCount > 0 ? Color.studioFG : Color.studioSubtle)

                            if project.hasPlan {
                                Text("·")
                                Text(
                                    "\(project.transitionCount) \(project.transitionCount == 1 ? "transição" : "transições")"
                                        + (project.estimatedDurationSec.map { " · \(MusicMetadata.formatTime($0))" } ?? "")
                                )
                                .foregroundStyle(Color.studioMuted)
                            }

                            if project.hasRender {
                                Text("·")
                                Text("Exportado")
                                    .foregroundStyle(Color.studioOK)
                            }

                            if let score = project.reviewScore {
                                Text("·")
                                Label("IA \(Int(score.rounded()))", systemImage: "sparkles")
                                    .foregroundStyle(Color.studioFX)
                            }

                            Text("·")
                            Text(Self.formatRelativeTime(project.updatedAt))
                        }
                        .studioNumericFont(.caption)
                        .foregroundStyle(Color.studioSubtle)

                        Text(project.path)
                            .studioNumericFont(.caption2)
                            .foregroundStyle(Color.studioSubtle)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .textSelection(.enabled)
                    }

                    Spacer()

                    HStack(spacing: 6) {
                        if !project.isActive && project.exists {
                            Button("Abrir") {
                                Task {
                                    await store.openProject(project.id)
                                    dismiss()
                                }
                            }
                            .buttonStyle(.bordered)
                            .disabled(store.isBusy || submitting)
                        }

                        if project.exists {
                            Button {
                                confirmDeleteId = nil
                                editingId = project.id
                                editName = project.name
                                editDesc = project.description
                            } label: {
                                Image(systemName: "pencil")
                            }
                            .buttonStyle(.borderless)
                            .disabled(submitting)
                            .help("Renomear \(project.name)")

                            Button {
                                Task {
                                    await store.duplicateProject(project.id)
                                    dismiss()
                                }
                            } label: {
                                Image(systemName: "doc.on.doc")
                            }
                            .buttonStyle(.borderless)
                            .disabled(store.isBusy || submitting)
                            .help("Duplicar \(project.name)")

                            Button {
                                NativeDialogs.revealInFinder(project.path)
                            } label: {
                                Image(systemName: "folder")
                            }
                            .buttonStyle(.borderless)
                            .help("Mostrar pasta no Finder")
                        }

                        Button(role: .destructive) {
                            confirmDeleteId = isConfirmingDelete ? nil : project.id
                        } label: {
                            Image(systemName: "trash")
                        }
                        .buttonStyle(.borderless)
                        .disabled(store.isBusy || submitting)
                        .help("Remover \(project.name)")
                    }
                }

                if isConfirmingDelete {
                    Divider()

                    HStack(spacing: 8) {
                        Text(
                            project.isManaged && project.exists
                                ? "Remover só da lista ou apagar também a pasta deste projeto?"
                                : "Remover este projeto da lista? Os arquivos na pasta não serão apagados."
                        )
                        .font(.caption)
                        .foregroundStyle(Color.studioMuted)

                        Spacer()

                        Button("Cancelar") {
                            confirmDeleteId = nil
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)

                        Button("Remover da lista") {
                            confirmDeleteId = nil
                            Task { await store.deleteProject(project.id, deleteFiles: false) }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(store.isBusy || submitting)

                        if project.isManaged && project.exists {
                            Button(role: .destructive) {
                                confirmDeleteId = nil
                                Task { await store.deleteProject(project.id, deleteFiles: true) }
                            } label: {
                                Label("Apagar pasta", systemImage: "trash")
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .disabled(store.isBusy || submitting)
                        }
                    }
                }
            }
        }
        .padding(.vertical, 4)
    }

    // MARK: - Actions & Helpers

    private func submitCreate() async {
        let clean = newName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        submitting = true
        defer { submitting = false }
        let cleanDir = newDir.trimmingCharacters(in: .whitespacesAndNewlines)
        let ok = await store.createProject(
            name: clean,
            directory: cleanDir.isEmpty ? nil : cleanDir,
            description: newDesc.trimmingCharacters(in: .whitespacesAndNewlines)
        )
        if ok {
            creating = false
            dismiss()
        }
    }

    private func commitEdit(_ project: ProjectSummary) async {
        let clean = editName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        submitting = true
        defer { submitting = false }
        let ok = await store.renameProject(
            project.id,
            name: clean,
            description: editDesc.trimmingCharacters(in: .whitespacesAndNewlines)
        )
        if ok {
            editingId = nil
        }
    }

    static func formatRelativeTime(_ ts: Double) -> String {
        let now = Date().timeIntervalSince1970
        let diffSec = max(0, Int((now - ts).rounded()))
        if diffSec < 45 { return "agora" }
        let min = diffSec / 60
        if min < 60 { return "há \(min) min" }
        let hrs = min / 60
        if hrs < 24 { return "há \(hrs)h" }
        let days = hrs / 24
        if days == 1 { return "ontem" }
        if days < 30 { return "há \(days)d" }
        let date = Date(timeIntervalSince1970: ts)
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "pt_BR")
        formatter.dateFormat = "dd MMM"
        return formatter.string(from: date)
    }
}

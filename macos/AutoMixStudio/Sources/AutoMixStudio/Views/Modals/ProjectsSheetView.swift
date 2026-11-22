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
            // Cabeçalho
            HStack(alignment: .top, spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 8) {
                        Image(systemName: "folder.badge.gearshape")
                            .foregroundStyle(Color.studioAccent)
                        Text("Projetos")
                            .font(.system(size: 17, weight: .semibold))
                            .foregroundStyle(Color.studioFG)
                        BadgePill("\(store.projects.count)", color: .studioMuted)
                    }
                    Text("Cada projeto salva automaticamente suas músicas, mix, revisões da IA e arquivos exportados.")
                        .font(.system(size: 12.5))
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
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
                    .disabled(store.isBusy || submitting)

                    Button {
                        creating.toggle()
                    } label: {
                        Label("Novo projeto", systemImage: "plus")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .primary, size: .sm))
                    .disabled(store.isBusy || submitting)

                    Button {
                        dismiss()
                    } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundStyle(Color.studioMuted)
                    }
                    .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
                }
            }
            .padding(18)
            .background(Color.studioPanel)
            .overlay(alignment: .bottom) {
                Rectangle().fill(Color.studioLine).frame(height: 1)
            }

            // Conteúdo rolável
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    if store.isBusy {
                        HStack(spacing: 8) {
                            Image(systemName: "exclamationmark.triangle.fill")
                                .foregroundStyle(Color.studioWarn)
                            Text("Aguarde a tarefa atual terminar para trocar, criar ou remover projetos.")
                                .font(.system(size: 12))
                                .foregroundStyle(Color.studioWarn)
                        }
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(RoundedRectangle(cornerRadius: 8).fill(Color.studioWarn.opacity(0.10)))
                        .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(Color.studioWarn.opacity(0.30), lineWidth: 1))
                    }

                    if creating {
                        createProjectCard
                    }

                    if store.projects.count >= 4 {
                        HStack(spacing: 8) {
                            Image(systemName: "magnifyingglass")
                                .foregroundStyle(Color.studioSubtle)
                            TextField("Buscar projeto por nome, nota ou pasta…", text: $searchQuery)
                                .textFieldStyle(.plain)
                                .font(.system(size: 12.5))
                                .foregroundStyle(Color.studioFG)
                        }
                        .studioFieldChrome()
                    }

                    if filteredProjects.isEmpty {
                        Text("Nenhum projeto encontrado para “\(searchQuery)”.")
                            .font(.system(size: 13))
                            .foregroundStyle(Color.studioMuted)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 32)
                    } else {
                        VStack(spacing: 10) {
                            ForEach(filteredProjects) { project in
                                projectRow(project)
                            }
                        }
                    }
                }
                .padding(18)
            }
            .background(Color.studioBase)

            // Rodapé
            HStack {
                Text("Workspace: \(store.studioRoot ?? "~/.automix")")
                    .studioMono(size: 11)
                    .foregroundStyle(Color.studioSubtle)
                    .lineLimit(1)
                    .textSelection(.enabled)
                Spacer()
                Text("Modelos de IA e revisões são compartilhados entre projetos")
                    .font(.system(size: 11))
                    .foregroundStyle(Color.studioSubtle)
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 10)
            .background(Color.studioPanel)
            .overlay(alignment: .top) {
                Rectangle().fill(Color.studioLine).frame(height: 1)
            }
        }
        .frame(width: 740, height: 640)
        .preferredColorScheme(.dark)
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

    // MARK: - Novo Projeto Inline

    private var createProjectCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("NOVO PROJETO")
                    .studioMono(size: 10.5, weight: .bold)
                    .foregroundStyle(Color.studioAccent)
                Spacer()
                Button {
                    creating = false
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundStyle(Color.studioMuted)
                }
                .buttonStyle(.plain)
            }

            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Nome do projeto")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(Color.studioMuted)
                    TextField("Ex.: Sunset Rooftop Set", text: $newName)
                        .textFieldStyle(.plain)
                        .font(.system(size: 13))
                        .studioFieldChrome()
                }

                VStack(alignment: .leading, spacing: 4) {
                    Text("Notas (opcional)")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(Color.studioMuted)
                    TextField("Ex.: House 124 BPM, abertura de festa", text: $newDesc)
                        .textFieldStyle(.plain)
                        .font(.system(size: 13))
                        .studioFieldChrome()
                }
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("Pasta do projeto (opcional)")
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(Color.studioMuted)

                HStack(spacing: 8) {
                    TextField(
                        store.studioRoot.map { "Padrão: \($0)/projects/…" } ?? "Padrão: pasta de projetos do AutoMix",
                        text: $newDir
                    )
                    .textFieldStyle(.plain)
                    .studioMono(size: 11.5)
                    .studioFieldChrome()

                    Button {
                        Task {
                            if let picked = await NativeDialogs.pickProjectFolder() {
                                newDir = picked
                            }
                        }
                    } label: {
                        Label("Escolher…", systemImage: "folder.badge.plus")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
                }

                Text("Deixe em branco para criar automaticamente no workspace do AutoMix.")
                    .font(.system(size: 11))
                    .foregroundStyle(Color.studioSubtle)
            }

            HStack {
                Spacer()
                Button("Cancelar") {
                    creating = false
                }
                .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))

                Button {
                    Task { await submitCreate() }
                } label: {
                    Label("Criar e abrir", systemImage: "plus")
                }
                .buttonStyle(StudioButtonStyle(variant: .primary, size: .sm))
                .disabled(newName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || store.isBusy || submitting)
            }
        }
        .padding(14)
        .studioCard(cornerRadius: 12, borderColor: Color.studioAccent.opacity(0.45))
    }

    // MARK: - Linha do Projeto

    private func projectRow(_ project: ProjectSummary) -> some View {
        let isEditing = editingId == project.id
        let isConfirmingDelete = confirmDeleteId == project.id

        return VStack(alignment: .leading, spacing: 10) {
            if isEditing {
                HStack(spacing: 10) {
                    TextField("Nome do projeto", text: $editName)
                        .textFieldStyle(.plain)
                        .font(.system(size: 13))
                        .studioFieldChrome()
                    TextField("Notas opcionais…", text: $editDesc)
                        .textFieldStyle(.plain)
                        .font(.system(size: 13))
                        .studioFieldChrome()
                }
                HStack {
                    Spacer()
                    Button("Cancelar") {
                        editingId = nil
                    }
                    .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))

                    Button {
                        Task { await commitEdit(project) }
                    } label: {
                        Label("Salvar", systemImage: "checkmark")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .primary, size: .sm))
                    .disabled(editName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || submitting)
                }
            } else {
                HStack(alignment: .top, spacing: 12) {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: 8) {
                            Image(systemName: "opticaldisc")
                                .foregroundStyle(project.isActive ? Color.studioAccent : Color.studioSubtle)

                            Text(project.name)
                                .font(.system(size: 14, weight: .semibold))
                                .foregroundStyle(Color.studioFG)

                            if project.isActive {
                                BadgePill("ATIVO", color: .studioAccent)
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
                                .font(.system(size: 12))
                                .foregroundStyle(Color.studioMuted)
                                .lineLimit(1)
                        }

                        HStack(spacing: 8) {
                            Text(
                                project.trackCount == 0
                                    ? "Vazio"
                                    : (project.trackCount == 1 ? "1 música" : "\(project.trackCount) músicas")
                            )
                            .foregroundStyle(project.trackCount > 0 ? Color.studioFG.opacity(0.88) : Color.studioSubtle)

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
                        .studioMono(size: 11)
                        .foregroundStyle(Color.studioSubtle)

                        Text(project.path)
                            .studioMono(size: 10.5)
                            .foregroundStyle(Color.studioSubtle.opacity(0.85))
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
                            .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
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
                                    .font(.system(size: 11.5))
                            }
                            .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
                            .disabled(submitting)
                            .help("Renomear \(project.name)")

                            Button {
                                Task {
                                    await store.duplicateProject(project.id)
                                    dismiss()
                                }
                            } label: {
                                Image(systemName: "doc.on.doc")
                                    .font(.system(size: 11.5))
                            }
                            .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
                            .disabled(store.isBusy || submitting)
                            .help("Duplicar \(project.name)")

                            Button {
                                NativeDialogs.revealInFinder(project.path)
                            } label: {
                                Image(systemName: "folder")
                                    .font(.system(size: 11.5))
                            }
                            .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
                            .help("Mostrar pasta no Finder")
                        }

                        Button {
                            confirmDeleteId = isConfirmingDelete ? nil : project.id
                        } label: {
                            Image(systemName: "trash")
                                .font(.system(size: 11.5))
                                .foregroundStyle(Color.studioBad)
                        }
                        .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
                        .disabled(store.isBusy || submitting)
                        .help("Remover \(project.name)")
                    }
                }

                if isConfirmingDelete {
                    Divider().overlay(Color.studioLine)
                    HStack {
                        Text(
                            project.isManaged && project.exists
                                ? "Remover só da lista ou apagar também a pasta deste projeto?"
                                : "Remover este projeto da lista? Os arquivos na pasta não serão apagados."
                        )
                        .font(.system(size: 11.5))
                        .foregroundStyle(Color.studioMuted)

                        Spacer()

                        Button("Cancelar") {
                            confirmDeleteId = nil
                        }
                        .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))

                        Button("Remover da lista") {
                            confirmDeleteId = nil
                            Task { await store.deleteProject(project.id, deleteFiles: false) }
                        }
                        .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
                        .disabled(store.isBusy || submitting)

                        if project.isManaged && project.exists {
                            Button {
                                confirmDeleteId = nil
                                Task { await store.deleteProject(project.id, deleteFiles: true) }
                            } label: {
                                Label("Apagar pasta", systemImage: "trash")
                            }
                            .buttonStyle(StudioButtonStyle(variant: .danger, size: .sm))
                            .disabled(store.isBusy || submitting)
                        }
                    }
                }
            }
        }
        .padding(14)
        .background(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .fill(project.isActive ? Color.studioRaised : Color.studioWell.opacity(0.65))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(project.isActive ? Color.studioAccent.opacity(0.45) : Color.studioLine, lineWidth: 1)
        )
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

"""Launcher do AutoMix Studio: janela desktop nativa macOS (pywebview) com fallback para navegador."""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

import uvicorn

from ..cancellation import OperationCancelled, raise_if_cancelled
from .server import STATIC_DIR, create_app
from .state import Job, StudioState


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _wait_for_server(url: str, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    health_url = f"{url.rstrip('/')}/api/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=0.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.08)
    return False


class NativeBridge:
    """API nativa macOS/Desktop exposta ao JavaScript via `window.pywebview.api`."""

    def __init__(self) -> None:
        self._window: Any = None

    def attach(self, window: Any) -> None:
        self._window = window

    def is_native(self) -> bool:
        return True

    def pick_audio_files(self) -> list[str]:
        import webview

        if self._window is None:
            return []
        result = self._window.create_file_dialog(
            webview.FileDialog.OPEN,
            allow_multiple=True,
            file_types=("Arquivos de Áudio (*.wav;*.mp3;*.flac;*.m4a;*.ogg;*.aiff;*.aif)", "Todos (*.*)"),
        )
        return [str(p) for p in result] if result else []

    def pick_audio_folder(self) -> list[str]:
        import webview

        if self._window is None:
            return []
        result = self._window.create_file_dialog(webview.FileDialog.FOLDER)
        return [str(p) for p in result] if result else []

    def pick_project_folder(self) -> str | None:
        import webview

        if self._window is None:
            return None
        result = self._window.create_file_dialog(webview.FileDialog.FOLDER)
        return str(result[0]) if result else None

    def pick_mixplan(self) -> str | None:
        import webview

        if self._window is None:
            return None
        result = self._window.create_file_dialog(
            webview.FileDialog.OPEN,
            allow_multiple=False,
            file_types=("Roteiro AutoMix (*.yaml;*.yml)",),
        )
        return str(result[0]) if result else None

    def save_mixplan_dialog(self, default_name: str = "mix.yaml") -> str | None:
        import webview

        if self._window is None:
            return None
        result = self._window.create_file_dialog(
            webview.FileDialog.SAVE,
            save_filename=default_name,
            file_types=("Roteiro AutoMix (*.yaml)",),
        )
        if not result:
            return None
        return str(result[0] if isinstance(result, (list, tuple)) else result)

    def save_audio_dialog(self, default_name: str = "automix_set.wav") -> str | None:
        import webview

        if self._window is None:
            return None
        result = self._window.create_file_dialog(
            webview.FileDialog.SAVE,
            save_filename=default_name,
            file_types=("Áudio (*.wav;*.flac;*.mp3;*.m4a;*.ogg)",),
        )
        if not result:
            return None
        return str(result[0] if isinstance(result, (list, tuple)) else result)

    def pick_model_file(self) -> str | None:
        import webview

        if self._window is None:
            return None
        result = self._window.create_file_dialog(
            webview.FileDialog.OPEN,
            allow_multiple=False,
            file_types=("Modelo PyTorch (*.pt)",),
        )
        return str(result[0]) if result else None

    def reveal_in_finder(self, path: str) -> bool:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            return False
        if sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(p)])
            return True
        if sys.platform.startswith("linux"):
            subprocess.Popen(["xdg-open", str(p.parent)])
            return True
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", str(p)])
            return True
        return False


def launch_gui(
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    browser: bool = False,
    debug: bool = False,
    workspace: str | Path | None = None,
    project: str | Path | None = None,
    plan_path: str | Path | None = None,
    inputs: list[str] | None = None,
    no_open: bool = False,
) -> int:
    """Inicia o servidor FastAPI do AutoMix Studio e abre a janela nativa (pywebview) ou navegador."""
    if not (STATIC_DIR / "index.html").exists():
        print(
            "Aviso: assets do frontend não encontrados em src/automix/gui/static/. "
            "Execute `npm --prefix frontend run build` para compilar a interface.",
            file=sys.stderr,
        )

    # Se o usuário passou uma pasta de projeto AutoMix (com project.json) como único argumento, abre como projeto
    resolved_project = project
    resolved_inputs = list(inputs) if inputs else None
    if resolved_project is None and resolved_inputs and len(resolved_inputs) == 1:
        cand = Path(resolved_inputs[0]).expanduser()
        if (cand.is_dir() and (cand / "project.json").exists()) or (cand.is_file() and cand.name == "project.json"):
            resolved_project = cand
            resolved_inputs = None

    actual_port = port if port > 0 else _find_free_port(host)
    state = StudioState(
        workspace_dir=Path(workspace) if workspace else None,
        project=resolved_project,
    )
    app = create_app(state)

    # Pré-carrega plano, faixas pendentes do projeto ou músicas passadas via CLI em tarefa gerenciada
    def _preload_job(job: Job) -> dict[str, Any]:
        changed = False
        pending: list[Path] = list(state.pending_analysis_paths)
        if plan_path:
            raise_if_cancelled(job.should_cancel)
            p = Path(plan_path).expanduser().resolve()
            if p.exists():
                from ..io import load_mixplan, save_mixplan
                from .projects import is_within, rebase_mixplan_paths

                try:
                    loaded = load_mixplan(p)
                    with state._lock:
                        raise_if_cancelled(job.should_cancel)
                        if is_within(p, state.workspace_dir):
                            state.plan = loaded
                            state.plan_path = p
                            state.plan_base_dir = p.parent.resolve()
                        else:
                            rebased = rebase_mixplan_paths(loaded, p.parent.resolve(), state.workspace_dir)
                            dest = state.workspace_dir / "mix.yaml"
                            save_mixplan(rebased, dest)
                            state.plan = rebased
                            state.plan_path = dest
                            state.plan_base_dir = state.workspace_dir
                        changed = True
                        for entry in state.plan.tracks:
                            ep = Path(entry.file).expanduser()
                            rp = ep.resolve() if ep.is_absolute() else (state.plan_base_dir / ep).resolve()
                            if rp.exists() and state.find_track_by_path(str(rp)) is None and rp not in pending:
                                pending.append(rp)
                except OperationCancelled:
                    raise
                except Exception as exc:
                    print(f"Aviso: falha ao carregar {p}: {exc}", file=sys.stderr)
        if resolved_inputs:
            from .server import _collect_audio_paths

            try:
                for p in _collect_audio_paths(resolved_inputs):
                    if p not in pending:
                        pending.append(p)
            except Exception as exc:
                print(f"Aviso: falha ao coletar músicas: {exc}", file=sys.stderr)

        analyzed = 0
        if pending:
            from ..render import analyze_or_load
            from .state import compute_rgb_waveform

            try:
                for idx, p in enumerate(pending):
                    if job.should_cancel():
                        if changed:
                            state.save_project()
                        raise_if_cancelled(job.should_cancel)
                    state.jobs.update(
                        job,
                        progress=idx / max(1, len(pending)) * 0.92,
                        message=f"Analisando música {idx + 1} de {len(pending)}: {p.name}…",
                    )
                    ana, jpath = analyze_or_load(p, cache_json=True, prefer_neural_beats=False)
                    if job.should_cancel():
                        if changed:
                            state.save_project()
                        raise_if_cancelled(job.should_cancel)
                    rec = state.upsert_track(p, ana, jpath)
                    if rec.waveform is None:
                        state.set_track_waveform(rec, compute_rgb_waveform(p, n_bins=420))
                    changed = True
                    analyzed += 1
                state.pending_analysis_paths = []
            except OperationCancelled:
                raise
            except Exception as exc:
                print(f"Aviso: falha ao pré-carregar músicas: {exc}", file=sys.stderr)

        if changed:
            state.save_project()
        return {"analyzed": analyzed}

    if plan_path or resolved_inputs or state.pending_analysis_paths:
        state.jobs.submit("analyze", _preload_job)

    config = uvicorn.Config(
        app,
        host=host,
        port=actual_port,
        log_level="info" if debug else "warning",
        access_log=debug,
    )
    server = uvicorn.Server(config)
    server_thread = threading.Thread(target=server.run, name="automix-api", daemon=True)
    server_thread.start()

    url = f"http://{host}:{actual_port}"
    if not _wait_for_server(url, timeout=10.0):
        print("Erro: servidor AutoMix Studio não respondeu a tempo.", file=sys.stderr)
        return 1

    use_native = not browser
    if use_native:
        try:
            import webview
        except ImportError:
            print("pywebview não instalado — abrindo AutoMix Studio no navegador.", file=sys.stderr)
            use_native = False

    if use_native:
        import webview

        bridge = NativeBridge()
        window = webview.create_window(
            title="AutoMix Studio — AI DJ Engine",
            url=url,
            js_api=bridge,
            width=1460,
            height=920,
            min_size=(1120, 720),
            background_color="#0a0d14",
            text_select=True,
        )
        bridge.attach(window)
        try:
            webview.start(debug=debug)
        finally:
            server.should_exit = True
            server_thread.join(timeout=2.0)
            # Tarefas em threads não-daemon: pede o cancelamento e espera cada uma parar num ponto seguro
            state.jobs.shutdown(timeout=10.0)
        return 0

    print(f"AutoMix Studio rodando em {url} (pressione Ctrl+C para encerrar)")
    if not no_open:
        webbrowser.open(url)
    try:
        while server_thread.is_alive():
            time.sleep(0.25)
    except KeyboardInterrupt:
        server.should_exit = True
        server_thread.join(timeout=2.0)
        state.jobs.shutdown(timeout=10.0)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="automix-gui", description="Abre o AutoMix Studio GUI.")
    parser.add_argument(
        "inputs", nargs="*", help="pasta de projeto ou arquivos/pastas de música para importar ao abrir",
    )
    parser.add_argument("--project", help="nome ou pasta do projeto AutoMix para abrir (ou criar)")
    parser.add_argument("--plan", help="arquivo mix.yaml para abrir inicialmente")
    parser.add_argument("--browser", action="store_true", help="abre no navegador em vez da janela desktop nativa")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0, help="porta HTTP (0 = automática)")
    parser.add_argument("--workspace", help="diretório raiz do estúdio (projetos, modelos e cache)")
    parser.add_argument("--debug", action="store_true", help="ativa logs detalhados e DevTools")
    parser.add_argument("--no-open", action="store_true", help="não abre navegador automaticamente (modo --browser)")
    args = parser.parse_args(argv)
    return launch_gui(
        host=args.host,
        port=args.port,
        browser=args.browser,
        debug=args.debug,
        workspace=args.workspace,
        project=args.project,
        plan_path=args.plan,
        inputs=args.inputs or None,
        no_open=args.no_open,
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

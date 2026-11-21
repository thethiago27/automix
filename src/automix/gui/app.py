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

from .server import STATIC_DIR, create_app
from .state import StudioState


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

    actual_port = port if port > 0 else _find_free_port(host)
    state = StudioState(workspace_dir=Path(workspace) if workspace else None)
    app = create_app(state)

    # Pré-carrega plano ou faixas passados via CLI em background após o boot
    def _preload() -> None:
        if plan_path:
            p = Path(plan_path).expanduser().resolve()
            if p.exists():
                from ..io import load_mixplan

                try:
                    state.plan = load_mixplan(p)
                    state.plan_path = p
                    state.plan_base_dir = p.parent.resolve()
                except Exception as exc:
                    print(f"Aviso: falha ao carregar {p}: {exc}", file=sys.stderr)
        if inputs:
            from ..render import analyze_or_load
            from .server import _collect_audio_paths
            from .state import compute_rgb_waveform

            try:
                paths = _collect_audio_paths(inputs)
                for p in paths:
                    ana, jpath = analyze_or_load(p, cache_json=True, prefer_neural_beats=False)
                    rec = state.upsert_track(p, ana, jpath)
                    rec.waveform = compute_rgb_waveform(p, n_bins=420)
            except Exception as exc:
                print(f"Aviso: falha ao pré-carregar músicas: {exc}", file=sys.stderr)

    if plan_path or inputs:
        threading.Thread(target=_preload, name="automix-preload", daemon=True).start()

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
            background_color="#07090e",
            text_select=True,
        )
        bridge.attach(window)
        try:
            webview.start(debug=debug)
        finally:
            server.should_exit = True
            server_thread.join(timeout=2.0)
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
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="automix-gui", description="Abre o AutoMix Studio GUI.")
    parser.add_argument("inputs", nargs="*", help="arquivos ou pastas de música para importar ao abrir")
    parser.add_argument("--plan", help="arquivo mix.yaml para abrir inicialmente")
    parser.add_argument("--browser", action="store_true", help="abre no navegador em vez da janela desktop nativa")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0, help="porta HTTP (0 = automática)")
    parser.add_argument("--workspace", help="diretório de trabalho do estúdio")
    parser.add_argument("--debug", action="store_true", help="ativa logs detalhados e DevTools")
    parser.add_argument("--no-open", action="store_true", help="não abre navegador automaticamente (modo --browser)")
    args = parser.parse_args(argv)
    return launch_gui(
        host=args.host,
        port=args.port,
        browser=args.browser,
        debug=args.debug,
        workspace=args.workspace,
        plan_path=args.plan,
        inputs=args.inputs or None,
        no_open=args.no_open,
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

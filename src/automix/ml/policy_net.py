"""Rede Neural Controladora de Transições DJ (`TransitionPolicyNet`, inspirada no DJtransGAN).

Recebe os espectros alinhados por batida das faixas A e B (48 canais por passo temporal) e prevê:
1. Distribuição de probabilidade sobre os 7 estilos de transição DJ;
2. Curvas contínuas de automação (faders, EQ 3-bandas, filtro Color FX, envio de FX)
   decodificadas com garantia analítica de condições de contorno.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import torch
import torch.nn as nn

from ..domain import TRANSITION_STYLES, AutomationCurves, TransitionStyle
from .ddsp_mixer import DecodedCurves, TransitionContext, decode_mixer_params


class _ResConv1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad),
            nn.GroupNorm(4, channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad),
            nn.GroupNorm(4, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class TransitionPolicyNet(nn.Module):
    """Arquitetura multi-escala 1D-ResNet + BiGRU para controle neural de transições DJ."""

    def __init__(self, in_features: int = 48, hidden_dim: int = 64, n_styles: int = len(TRANSITION_STYLES)):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.n_styles = n_styles

        self.in_proj = nn.Sequential(
            nn.Conv1d(in_features, hidden_dim, kernel_size=1),
            nn.GroupNorm(4, hidden_dim),
            nn.GELU(),
        )
        self.conv_local = _ResConv1D(hidden_dim, kernel_size=3)
        self.conv_phrase = _ResConv1D(hidden_dim, kernel_size=5)

        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.1,
        )

        # Cabeça de curvas contínuas por passo temporal -> 12 canais brutos
        self.curve_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 12),
        )

        # Atenção temporal para classificar o estilo global da transição
        self.attn_pool = nn.Linear(hidden_dim, 1)
        self.style_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_styles),
        )

    def forward(self, seq_features: torch.Tensor, allow_filter: bool = True) -> tuple[torch.Tensor, DecodedCurves]:
        """`seq_features`: `(B, T, 48)` -> `(style_logits (B, 7), DecodedCurves)`."""
        # (B, T, C) -> (B, C, T) para convoluções temporais
        h = seq_features.transpose(1, 2)
        h = self.in_proj(h)
        h = self.conv_local(h)
        h = self.conv_phrase(h)

        # (B, T, H) para BiGRU
        h_seq = h.transpose(1, 2)
        h_gru, _ = self.gru(h_seq)
        h_out = h_seq + h_gru

        raw_curves = self.curve_head(h_out)
        curves = decode_mixer_params(raw_curves, allow_filter=allow_filter)

        attn_w = torch.softmax(self.attn_pool(h_out), dim=1)  # (B, T, 1)
        pooled = torch.sum(attn_w * h_out, dim=1)             # (B, H)
        style_logits = self.style_head(pooled)
        return style_logits, curves

    @torch.no_grad()
    def predict(
        self,
        ctx: TransitionContext,
        allow_filter: bool = True,
    ) -> tuple[TransitionStyle, dict[TransitionStyle, float], AutomationCurves]:
        """Executa inferência para uma única transição (retrocompatível com checkpoints de 7, 10 ou 11 estilos)."""
        self.eval()
        device = next(self.parameters()).device
        logits, dec = self.forward(ctx.seq_features.to(device), allow_filter=allow_filter)
        probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
        active_styles = TRANSITION_STYLES[: self.n_styles]
        prob_map: dict[TransitionStyle, float] = {
            style: float(probs[i]) for i, style in enumerate(active_styles)
        }
        best_style = active_styles[int(probs.argmax())]
        return best_style, prob_map, dec.to_automation_curves(0)

    def save_checkpoint(self, path: str | Path, metadata: dict | None = None) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "in_features": self.in_features,
            "hidden_dim": self.hidden_dim,
            "n_styles": self.n_styles,
            "state_dict": self.state_dict(),
            "metadata": metadata or {},
        }
        tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            torch.save(payload, tmp)
            os.replace(tmp, dest)
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise
        return dest

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> TransitionPolicyNet:
        payload = torch.load(Path(path), map_location=device, weights_only=True)
        model = cls(
            in_features=int(payload["in_features"]),
            hidden_dim=int(payload["hidden_dim"]),
            n_styles=int(payload["n_styles"]),
        )
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        model.eval()
        return model

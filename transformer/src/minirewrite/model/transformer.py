"""The complete encoder-decoder model."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from minirewrite.model.layers import DecoderLayer, EncoderLayer


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    d_model: int = 256
    num_heads: int = 4
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    dim_feedforward: int = 1024
    dropout: float = 0.1
    max_positions: int = 512  # longest sequence the position table supports
    pad_id: int = 0

    def __post_init__(self) -> None:
        if self.d_model % self.num_heads:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.d_model % 2:
            raise ValueError("d_model must be even for sinusoidal positions")
        for name in ("vocab_size", "num_encoder_layers", "num_decoder_layers", "dim_feedforward"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


def sinusoidal_positions(max_positions: int, d_model: int) -> torch.Tensor:
    """(max_positions, d_model) table from "Attention Is All You Need", section 3.5.

    PE[pos, 2i] = sin(pos / 10000^(2i/d)), PE[pos, 2i+1] = cos(pos / 10000^(2i/d)).
    Each dimension pair is a wave of a different wavelength, so every position gets a unique
    pattern, and nearby positions get similar ones.
    """
    positions = torch.arange(max_positions, dtype=torch.float32).unsqueeze(1)  # (P, 1)
    frequencies = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    table = torch.zeros(max_positions, d_model)
    table[:, 0::2] = torch.sin(positions * frequencies)
    table[:, 1::2] = torch.cos(positions * frequencies)
    return table


class Seq2SeqTransformer(nn.Module):
    """Encoder-decoder Transformer with one embedding table shared by the encoder, the decoder,
    and the output projection (they all use the same vocabulary)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model
        self.embedding = nn.Embedding(config.vocab_size, d, padding_idx=config.pad_id)
        # std 1/sqrt(d) here, times sqrt(d) in _embed, gives embeddings of roughly unit scale.
        nn.init.normal_(self.embedding.weight, std=d**-0.5)
        with torch.no_grad():
            self.embedding.weight[config.pad_id].zero_()
        # A buffer moves with .to(device) and is saved in state_dict, but is not trained.
        self.register_buffer(
            "positions", sinusoidal_positions(config.max_positions, d), persistent=False
        )
        self.embed_dropout = nn.Dropout(config.dropout)

        layer_args = (d, config.num_heads, config.dim_feedforward, config.dropout)
        self.encoder_layers = nn.ModuleList(
            EncoderLayer(*layer_args) for _ in range(config.num_encoder_layers)
        )
        self.decoder_layers = nn.ModuleList(
            DecoderLayer(*layer_args) for _ in range(config.num_decoder_layers)
        )
        self.encoder_norm = nn.LayerNorm(d)
        self.decoder_norm = nn.LayerNorm(d)

    def encode(self, source_ids: torch.Tensor, source_mask: torch.Tensor) -> torch.Tensor:
        """source_ids, source_mask (B, S) -> memory (B, S, d_model)."""
        self._check_inputs(source_ids, source_mask, "source")
        x = self._embed(source_ids)
        attn_mask = source_mask[:, None, None, :]  # (B, 1, 1, S): which keys are real
        for layer in self.encoder_layers:
            x = layer(x, attn_mask)
        return self.encoder_norm(x)

    def decode(
        self,
        decoder_input_ids: torch.Tensor,
        memory: torch.Tensor,
        source_mask: torch.Tensor,
        decoder_mask: torch.Tensor,
    ) -> torch.Tensor:
        """decoder_input_ids (B, T) + memory (B, S, d_model) -> logits (B, T, vocab_size)."""
        self._check_inputs(decoder_input_ids, decoder_mask, "decoder")
        length = decoder_input_ids.shape[1]
        causal = torch.ones(
            length, length, dtype=torch.bool, device=decoder_input_ids.device
        ).tril()
        # (T, T) lower triangle & (B, 1, 1, T) real keys -> (B, 1, T, T)
        self_mask = causal & decoder_mask[:, None, None, :]
        cross_mask = source_mask[:, None, None, :]
        x = self._embed(decoder_input_ids)
        for layer in self.decoder_layers:
            x = layer(x, memory, self_mask, cross_mask)
        # Output projection reuses the embedding matrix (weight tying): fewer parameters, and
        # the same vector represents a token going in and coming out.
        return F.linear(self.decoder_norm(x), self.embedding.weight)

    def forward(
        self,
        source_ids: torch.Tensor,
        source_mask: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        decoder_mask: torch.Tensor,
    ) -> torch.Tensor:
        memory = self.encode(source_ids, source_mask)
        return self.decode(decoder_input_ids, memory, source_mask, decoder_mask)

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        length = ids.shape[1]
        x = self.embedding(ids) * math.sqrt(self.config.d_model) + self.positions[:length]
        return self.embed_dropout(x)

    def _check_inputs(self, ids: torch.Tensor, mask: torch.Tensor, name: str) -> None:
        if ids.dim() != 2 or ids.shape != mask.shape:
            raise ValueError(
                f"{name} ids and mask must both be (batch, length); "
                f"got {tuple(ids.shape)} and {tuple(mask.shape)}"
            )
        if ids.shape[1] > self.config.max_positions:
            raise ValueError(
                f"{name} length {ids.shape[1]} exceeds max_positions {self.config.max_positions}"
            )
        if mask.dtype != torch.bool:
            raise TypeError(f"{name} mask must be bool, got {mask.dtype}")
        # Every sequence needs at least one real token, or its attention rows have nothing to see.
        if not bool(mask[:, 0].all()):
            raise ValueError(
                f"every {name} sequence must start with a real token (empty sequence?)"
            )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

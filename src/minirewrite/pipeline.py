"""High-level user-facing pipeline for MiniRewrite.

Provides simple load() and rewrite() functions similar to pickle or Hugging Face.

Example:
    >>> import minirewrite
    >>> model = minirewrite.load("runs/rtx4060")
    >>> model.rewrite("send me report asap", tone="professional", style="polite")
    'Could you please send me report asap?'
"""

from pathlib import Path
from typing import List, Union
import torch

from minirewrite.inference.generate import rewrite as _rewrite
from minirewrite.model.transformer import ModelConfig, Seq2SeqTransformer
from minirewrite.tokenizer.tokenizer import RewriteTokenizer
from minirewrite.training.trainer import load_model_for_inference, resolve_device


class MiniRewrite:
    """A self-contained pipeline for controlled text rewriting."""

    def __init__(self, model: Seq2SeqTransformer, tokenizer: RewriteTokenizer, device: torch.device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    @classmethod
    def from_pretrained(
        cls,
        model_dir_or_file: Union[str, Path] = "runs/rtx4060",
        checkpoint_name: str = "best.pt",
        device: str = "auto",
    ) -> "MiniRewrite":
        """Load trained MiniRewrite model and tokenizer from directory or file."""
        target_path = Path(model_dir_or_file)
        dev = resolve_device(device)

        # Support passing either directory or direct .pt file
        if target_path.is_file():
            run_dir = target_path.parent
            ckpt_name = target_path.name
        else:
            run_dir = target_path
            ckpt_name = checkpoint_name

        model, tokenizer = load_model_for_inference(run_dir, dev, ckpt_name)
        return cls(model, tokenizer, dev)

    def rewrite(
        self,
        text: Union[str, List[str]],
        task: str = "rewrite",
        tone: str = "professional",
        style: str = "polite",
        max_source_length: int = 128,
        max_new_tokens: int = 128,
    ) -> Union[str, List[str]]:
        """Rewrite one or more sentences with the specified controls.

        Allowed controls:
            task:  'rewrite', 'simplify', 'shorten'
            tone:  'professional', 'friendly', 'neutral', 'casual'
            style: 'polite', 'direct', 'concise', 'plain'
        """
        is_single = isinstance(text, str)
        texts = [text] if is_single else text

        requests = [{"source": t, "task": task, "tone": tone, "style": style} for t in texts]
        results = _rewrite(self.model, self.tokenizer, requests, max_source_length, max_new_tokens)
        return results[0] if is_single else results

    def __call__(self, *args, **kwargs):
        return self.rewrite(*args, **kwargs)


def load(model_dir_or_file: Union[str, Path] = "runs/rtx4060", checkpoint: str = "best.pt", device: str = "auto") -> MiniRewrite:
    """Convenience function to load the model in 1 line, similar to pickle.load()."""
    return MiniRewrite.from_pretrained(model_dir_or_file, checkpoint, device)

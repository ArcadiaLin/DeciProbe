"""SM80 (Ampere A800/A100) compatibility hook for SGLang Qwen4 QSA decode.

Why this exists:
  In `lmsysorg/sglang:qwen4`, QSA sparse decode falls back to `_resolve_flash_attn_varlen_func()`
  on GPUs without SM100/SM120 trtllm-gen decode. Because `flash_attn` (FA2) is not installed in
  the container, SGLang falls through to the vendored FA4 CuTeDSL kernel (`flash_attn.cute`),
  which requires SM90+ (Hopper/Blackwell) and fails with `MLIRError: unable to compute crd2idx`
  on SM80 (Ampere A800).

  SGLang already ships a CUDA-graph-safe Triton packed decode kernel
  (`sparse_gqa_packed_decode_triton`) in the same module (used on HIP/ROCm). On SM80 CUDA
  devices, this hook routes `_resolve_flash_attn_varlen_func` to that exact Triton kernel.
"""
from __future__ import annotations

import importlib.abc
import importlib.util
import sys

_TARGET_MODULE = "sglang.srt.layers.attention.qwen_sparse_attn_backend"


def _patch_qsa_backend(mod) -> None:
    import torch

    if not torch.cuda.is_available():
        return
    major, _ = torch.cuda.get_device_capability()
    if major >= 9:
        return

    from sglang.srt.layers.attention.qsa.sparse_attn import (
        sparse_gqa_packed_decode_triton,
    )

    def _sm80_triton_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q=1,
        max_seqlen_k=0,
        softmax_scale=None,
        causal=True,
        **kwargs,
    ):
        if max_seqlen_q != 1:
            raise ValueError(
                f"SM80 QSA Triton packed decode expects max_seqlen_q=1, got {max_seqlen_q}"
            )
        batch = q.shape[0]
        topk = int(max_seqlen_k)
        valid_counts = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).to(torch.int32)
        relative_indices = torch.arange(
            topk, dtype=torch.int32, device=q.device
        ).expand(batch, -1)
        relative_indices = relative_indices.masked_fill(
            relative_indices >= valid_counts[:, None], -1
        ).contiguous()
        return sparse_gqa_packed_decode_triton(
            q.contiguous(),
            k,
            v,
            relative_indices,
            cu_seqlens_q,
            cu_seqlens_k,
            valid_counts,
            softmax_scale,
        )

    def _resolve_flash_attn_varlen_func_sm80():
        return _sm80_triton_varlen_func

    mod._resolve_flash_attn_varlen_func = _resolve_flash_attn_varlen_func_sm80


class _QSABackendPatchFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != _TARGET_MODULE:
            return None
        # Avoid recursion by temporarily removing ourselves
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        orig_exec = spec.loader.exec_module

        def wrapped_exec(module):
            orig_exec(module)
            _patch_qsa_backend(module)

        spec.loader.exec_module = wrapped_exec
        return spec


if not any(isinstance(f, _QSABackendPatchFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _QSABackendPatchFinder())

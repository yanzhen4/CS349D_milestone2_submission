"""Model engine: tokenization, three forward paths (baseline / batched / paged),
and optional torch.compile wrapping."""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from miniengine.core import Request
from miniengine.kv_memory_pool import KVMemoryPool
from miniengine.model import (
    CausalLM,
    ModelConfig,
    PagedMeta,
    RotaryEmbedding,
    TransformerBlock,
    load_weights,
)
from miniengine.sampler import sample_token

logger = logging.getLogger(__name__)


class Engine:
    """Wraps CausalLM with mode-specific forward paths and a KV pool."""

    def __init__(
        self,
        model_path: str,
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
        mode: str = "batched",
        page_size: int = 32,
        mem_fraction_static: float = 0.85,
        torch_compile: bool = False,
    ):
        self.device = device
        self.dtype = dtype
        self.mode = mode
        self.page_size = page_size
        self.mem_fraction_static = mem_fraction_static
        self.torch_compile = torch_compile
        self.kv_pool: KVMemoryPool | None = None

        logger.info("Loading tokenizer from %s …", model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        config = ModelConfig.from_pretrained(model_path)
        logger.info(
            "Config: layers=%d, hidden=%d, heads=%d, kv_heads=%d, head_dim=%d, "
            "intermediate=%d, vocab=%d, tie_embed=%s",
            config.num_hidden_layers, config.hidden_size,
            config.num_attention_heads, config.num_key_value_heads,
            config.head_dim, config.intermediate_size,
            config.vocab_size, config.tie_word_embeddings,
        )

        # Meta-device build + direct safetensors load → never a CPU fp32 copy.
        with torch.device("meta"):
            self.model = CausalLM(config)
        load_weights(self.model, model_path, dtype=dtype, device=device)
        self.model.eval()

        self.stop_token_ids = self._collect_stop_token_ids()

        if self.mode == "paged":
            # flash-attn 2.x's paged-kv kernel hard-requires
            # block_size % 256 == 0; surface the constraint up front.
            if self.page_size % 256 != 0:
                raise ValueError(
                    f"--page-size must be a multiple of 256 in paged mode "
                    f"(flash-attn paged-kv kernel constraint), got {self.page_size}."
                )
            self._build_kv_pool(config)

        if self.torch_compile:
            self._apply_torch_compile(config)

        logger.info(
            "Engine ready  —  vocab=%d, stop_ids=%s, params=%dM",
            len(self.tokenizer),
            self.stop_token_ids,
            sum(p.numel() for p in self.model.parameters()) // 1_000_000,
        )

    def _collect_stop_token_ids(self) -> set[int]:
        ids: set[int] = set()
        for attr in ("eos_token_id", "pad_token_id"):
            tid = getattr(self.tokenizer, attr, None)
            if tid is not None:
                ids.add(tid)
        for token_str in ("<|im_end|>", "<|endoftext|>", "<|end|>"):
            tid = self.tokenizer.convert_tokens_to_ids(token_str)
            if tid is not None and tid != self.tokenizer.unk_token_id:
                ids.add(tid)
        return ids

    def _apply_torch_compile(self, config: ModelConfig) -> None:
        """Compile five sub-regions per block (narrow-island), avoiding the flash-attn graph break."""
        # Prime the RoPE cache so its .item()-bearing lazy-grow branch
        # never fires under compile (it would graph-break).
        max_pos = min(config.max_position_embeddings, 16384)
        for module in self.model.modules():
            if isinstance(module, RotaryEmbedding):
                module.extend_to(max_pos)
        logger.info("Pre-extended RoPE cos/sin cache to length %d", max_pos)

        opts = dict(mode="default", dynamic=True)
        n = 0
        for block in self.model.modules():
            if not isinstance(block, TransformerBlock):
                continue
            # First block uses bare input_layernorm; blocks 1+ go through
            # _add_norm_pre (fuses residual_add into the norm region).
            block.input_layernorm = torch.compile(block.input_layernorm, **opts)
            block._add_norm_pre = torch.compile(block._add_norm_pre, **opts)
            block._add_norm_post = torch.compile(block._add_norm_post, **opts)
            block.mlp = torch.compile(block.mlp, **opts)
            block.self_attn._proj_qkv_with_rope = torch.compile(
                block.self_attn._proj_qkv_with_rope, **opts
            )
            n += 1
        logger.info(
            "torch.compile: wrapped %d blocks "
            "(input_norm + qkv_with_rope + add_norm_pre + add_norm_post + mlp)",
            n,
        )

    def _build_kv_pool(self, config: ModelConfig) -> None:
        """Allocate the KV pool from (mem_fraction_static * total_vram) - weights_bytes."""
        if not torch.cuda.is_available() or self.device == "cpu":
            raise RuntimeError("paged mode currently requires a CUDA device")

        total_vram = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        weights_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())
        bytes_budget = int(self.mem_fraction_static * total_vram) - weights_bytes
        if bytes_budget <= 0:
            raise RuntimeError(
                f"mem_fraction_static={self.mem_fraction_static} leaves no room for the KV pool "
                f"(weights={weights_bytes / 1e9:.2f} GB, "
                f"budget={self.mem_fraction_static * total_vram / 1e9:.2f} GB)"
            )

        self.kv_pool = KVMemoryPool.from_budget(
            num_layers=config.num_hidden_layers,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            page_size=self.page_size,
            dtype=self.dtype,
            device=self.device,
            bytes_budget=bytes_budget,
        )
        logger.info(
            "KV pool ready  —  %s  (budget=%.2f GB, weights=%.2f GB, total_vram=%.2f GB)",
            self.kv_pool,
            bytes_budget / 1e9, weights_bytes / 1e9, total_vram / 1e9,
        )

    # ── Tokenization ────────────────────────────────────────────────────

    def tokenize_messages(self, messages: list[dict[str, str]]) -> list[int]:
        """Apply the model's chat template and tokenize into ids."""
        kwargs: dict[str, Any] = dict(
            tokenize=False,
            add_generation_prompt=True,
        )
        # Qwen3 models support enable_thinking; silently ignore if unsupported
        try:
            text = self.tokenizer.apply_chat_template(
                messages, enable_thinking=False, **kwargs
            )
        except TypeError:
            text = self.tokenizer.apply_chat_template(messages, **kwargs)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode_token(self, token_id: int) -> str:
        """Decode a single token id back to a string."""
        return self.tokenizer.decode([token_id], skip_special_tokens=True)

    # ── Forward passes ──────────────────────────────────────────────────

    @torch.inference_mode()
    def prefill(self, request: Request) -> int:
        """One-request prefill (baseline mode). Stores KV on the request,
        returns the first sampled token."""
        input_ids = torch.tensor([request.input_ids], dtype=torch.long, device=self.device)
        seq_len = input_ids.shape[1]
        position_ids = torch.arange(seq_len, device=self.device).unsqueeze(0)

        logits, kv_caches = self.model(input_ids, position_ids, kv_caches=None)
        request.kv_cache = kv_caches
        return sample_token(logits[:, -1, :], request.sampling_params, request.output_ids)

    @torch.inference_mode()
    def decode_step(self, request: Request) -> int:
        """One-request decode step (baseline mode). Reads the last
        generated token + cached KV, returns the next sampled token."""
        input_ids = torch.tensor([[request.output_ids[-1]]], dtype=torch.long, device=self.device)
        cache_len = request.kv_cache[0][0].shape[2]
        position_ids = torch.tensor([[cache_len]], device=self.device)

        logits, kv_caches = self.model(input_ids, position_ids, kv_caches=request.kv_cache)
        request.kv_cache = kv_caches
        return sample_token(logits[:, -1, :], request.sampling_params, request.output_ids)

    def is_stop_token(self, token_id: int) -> bool:
        return token_id in self.stop_token_ids

    @torch.inference_mode()
    def batched_decode(self, requests: list[Request]) -> list[int]:
        """Decode one token for every running request in one forward pass.

        Pads each request's KV cache to the longest in the batch, masks
        the padding, runs the model, then extracts each request's real
        KV (own prefix + the freshly-appended token) back onto it.
        """
        if not requests:
            return []

        batch_size = len(requests)
        num_layers = len(requests[0].kv_cache)

        # Stack last generated token from each request → (batch, 1)
        input_ids = torch.tensor(
            [[req.output_ids[-1]] for req in requests],
            dtype=torch.long,
            device=self.device,
        )

        # Each request's current KV length and the per-request RoPE position
        cache_lens = [req.kv_cache[0][0].shape[2] for req in requests]
        max_cache_len = max(cache_lens)
        position_ids = torch.tensor(
            [[cl] for cl in cache_lens],
            dtype=torch.long,
            device=self.device,
        )

        # Pad and stack KV caches per layer to (batch, kv_heads, max_cache_len, head_dim)
        padded_kv_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer_idx in range(num_layers):
            k_list, v_list = [], []
            for req in requests:
                k, v = req.kv_cache[layer_idx]
                pad_len = max_cache_len - k.shape[2]
                if pad_len > 0:
                    k = F.pad(k, (0, 0, 0, pad_len))
                    v = F.pad(v, (0, 0, 0, pad_len))
                k_list.append(k)
                v_list.append(v)
            padded_kv_caches.append(
                (torch.cat(k_list, dim=0), torch.cat(v_list, dim=0))
            )

        # Mask shape (batch, 1, 1, max_cache_len + 1): the attention forward
        # appends the new token to the cache, so kv_len = max_cache_len + 1.
        # Mask only the padding window [cl, max_cache_len) per request.
        attention_mask = torch.zeros(
            batch_size,
            1,
            1,
            max_cache_len + 1,
            device=self.device,
            dtype=self.dtype,
        )
        for i, cl in enumerate(cache_lens):
            attention_mask[i, 0, 0, cl:max_cache_len] = float("-inf")

        logits, new_kv_caches = self.model(
            input_ids,
            position_ids,
            kv_caches=padded_kv_caches,
            attention_mask=attention_mask,
        )

        # Extract each request's real KV (actual prefix + new token at -1).
        token_ids: list[int] = []
        for i, req in enumerate(requests):
            cl = cache_lens[i]
            per_req_kv = []
            for layer_idx in range(num_layers):
                k_full = new_kv_caches[layer_idx][0][i : i + 1]
                v_full = new_kv_caches[layer_idx][1][i : i + 1]
                k_new = torch.cat([k_full[:, :, :cl, :], k_full[:, :, -1:, :]], dim=2)
                v_new = torch.cat([v_full[:, :, :cl, :], v_full[:, :, -1:, :]], dim=2)
                per_req_kv.append((k_new, v_new))
            req.kv_cache = per_req_kv
            token_ids.append(
                sample_token(
                    logits[i : i + 1, -1, :], req.sampling_params, req.output_ids
                )
            )
        return token_ids

    @torch.inference_mode()
    def paged_prefill(self, requests: list[Request]) -> list[int]:
        """Pack all prompts into one varlen forward, scatter K/V into the
        pool. The scheduler must pre-allocate `request.page_indices` for
        each prompt; this method sets `seq_len` and returns the first
        sampled token per request (in the same order)."""
        if not requests:
            return []
        device = self.device
        page_size = self.kv_pool.page_size

        seq_lens = [r.num_input_tokens for r in requests]
        cu = [0]
        for sl in seq_lens:
            cu.append(cu[-1] + sl)

        flat_ids, flat_pos, flat_slot = [], [], []
        for r in requests:
            flat_ids.extend(r.input_ids)
            flat_pos.extend(range(r.num_input_tokens))
            for tok_idx in range(r.num_input_tokens):
                page_id = r.page_indices[tok_idx // page_size]
                flat_slot.append(page_id * page_size + (tok_idx % page_size))

        input_ids = torch.tensor(flat_ids, dtype=torch.long, device=device).unsqueeze(0)
        position_ids = torch.tensor(flat_pos, dtype=torch.long, device=device).unsqueeze(0)
        meta = PagedMeta(
            phase="prefill",
            page_size=page_size,
            cu_seqlens_q=torch.tensor(cu, dtype=torch.int32, device=device),
            cu_seqlens_k=torch.tensor(cu, dtype=torch.int32, device=device),
            max_seqlen_q=max(seq_lens),
            max_seqlen_k=max(seq_lens),
            slot_mapping=torch.tensor(flat_slot, dtype=torch.long, device=device),
        )

        # Project only the last position of each packed sequence; lm_head
        # over all sum_q tokens would alloc a multi-GB tensor we'd discard.
        hidden, _ = self.model.model(
            input_ids, position_ids,
            kv_caches=self.kv_pool.kv_caches, paged_meta=meta,
        )
        last_indices = torch.tensor(
            [cu[i + 1] - 1 for i in range(len(requests))],
            dtype=torch.long, device=device,
        )
        last_hidden = hidden[:, last_indices, :]
        if self.model.config.tie_word_embeddings:
            logits = F.linear(last_hidden, self.model.model.embed_tokens.weight)
        else:
            logits = self.model.lm_head(last_hidden)

        token_ids = []
        for i, r in enumerate(requests):
            tok = sample_token(logits[:, i, :], r.sampling_params, r.output_ids)
            r.seq_len = r.num_input_tokens
            token_ids.append(tok)
        return token_ids

    @torch.inference_mode()
    def paged_decode(self, requests: list[Request]) -> list[int]:
        """Decode one token per running request via flash_attn_with_kvcache.

        Each request must already have ≥1 page allocated and a non-zero
        seq_len. The scheduler allocates another page when the current
        last page just filled up — this method only runs the forward.
        """
        if not requests:
            return []
        device = self.device
        B = len(requests)

        input_ids = torch.tensor(
            [[r.output_ids[-1]] for r in requests], dtype=torch.long, device=device,
        )
        position_ids = torch.tensor(
            [[r.seq_len] for r in requests], dtype=torch.long, device=device,
        )
        cache_seqlens = torch.tensor(
            [r.seq_len for r in requests], dtype=torch.int32, device=device,
        )

        # Block table padded with 0; cache_seqlens bounds the kernel's read
        # range so the padding is never touched.
        max_pages = max(len(r.page_indices) for r in requests)
        block_table = torch.zeros((B, max_pages), dtype=torch.int32, device=device)
        for i, r in enumerate(requests):
            block_table[i, : len(r.page_indices)] = torch.tensor(
                r.page_indices, dtype=torch.int32, device=device,
            )

        meta = PagedMeta(
            phase="decode",
            page_size=self.kv_pool.page_size,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
        )

        logits, _ = self.model(
            input_ids, position_ids,
            kv_caches=self.kv_pool.kv_caches, paged_meta=meta,
        )
        token_ids = []
        for i, r in enumerate(requests):
            tok = sample_token(logits[i : i + 1, -1, :], r.sampling_params, r.output_ids)
            r.seq_len += 1
            token_ids.append(tok)
        return token_ids

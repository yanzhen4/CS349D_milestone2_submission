"""Pre-allocated paged KV cache memory pool (Milestone 2, Part A).

Per-layer tensors of shape (num_pages, page_size, num_kv_heads, head_dim) — the
layout flash_attn_with_kvcache expects, so Part B is a near pass-through and
tensor identities stay stable for CUDA graph capture (Part D).
"""

from __future__ import annotations

import torch


class KVMemoryPool:
    """Pre-allocated paged KV cache pool.

    Args:
        num_pages:    Total pages in the pool (capacity).
        page_size:    Tokens per page. Tunable knob — exposed as
                      `--page-size` on the CLI. Smaller = less
                      fragmentation, bigger page tables; larger = the
                      opposite.
        num_layers:   Number of transformer layers.
        num_kv_heads: KV heads per layer (GQA).
        head_dim:     Per-head dimension.
        dtype:        KV dtype (typically bfloat16).
        device:       e.g. "cuda".
    """

    def __init__(
        self,
        num_pages: int,
        page_size: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: str,
    ) -> None:
        if num_pages <= 0:
            raise ValueError(f"num_pages must be positive, got {num_pages}")
        if page_size <= 0:
            raise ValueError(f"page_size must be positive, got {page_size}")

        self.num_pages = num_pages
        self.page_size = page_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device

        page_shape = (num_pages, page_size, num_kv_heads, head_dim)
        self._kv_caches: list[tuple[torch.Tensor, torch.Tensor]] = [
            (
                torch.empty(page_shape, dtype=dtype, device=device),
                torch.empty(page_shape, dtype=dtype, device=device),
            )
            for _ in range(num_layers)
        ]

        # LIFO free list — allocation only happens at admission boundaries.
        self._free_pages: list[int] = list(range(num_pages))

    def allocate(self, num_pages: int) -> list[int]:
        """Reserve `num_pages` pages and return their indices.

        Raises RuntimeError if the pool cannot satisfy the request — the
        scheduler is expected to gate admission on `num_free` and never
        oversubscribe.
        """
        if num_pages < 0:
            raise ValueError(f"cannot allocate {num_pages} pages")
        if num_pages > len(self._free_pages):
            raise RuntimeError(
                f"KV pool exhausted: requested {num_pages} pages, "
                f"only {len(self._free_pages)} free"
            )
        return [self._free_pages.pop() for _ in range(num_pages)]

    def free(self, page_indices: list[int]) -> None:
        """Return the listed pages to the free pool."""
        self._free_pages.extend(page_indices)

    def pages_needed(self, seq_len: int) -> int:
        """How many pages are required to store `seq_len` tokens."""
        if seq_len < 0:
            raise ValueError(f"seq_len must be non-negative, got {seq_len}")
        return (seq_len + self.page_size - 1) // self.page_size

    @property
    def num_free(self) -> int:
        return len(self._free_pages)

    @property
    def kv_caches(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Per-layer (K, V) cache tensors.

        Identity is stable for the lifetime of the pool — callers may
        cache references and indexing kernels may rely on the addresses
        not changing.
        """
        return self._kv_caches

    @classmethod
    def from_budget(
        cls,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        bytes_budget: int,
    ) -> "KVMemoryPool":
        """Derive `num_pages` from a memory budget in bytes."""
        elem_bytes = torch.empty((), dtype=dtype).element_size()
        bytes_per_page = (
            2 * num_layers * page_size * num_kv_heads * head_dim * elem_bytes
        )
        num_pages = int(bytes_budget // bytes_per_page)
        if num_pages <= 0:
            raise ValueError(
                f"bytes_budget={bytes_budget} too small for one page "
                f"({bytes_per_page} bytes per page)"
            )
        return cls(
            num_pages=num_pages,
            page_size=page_size,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
        )

    def total_bytes(self) -> int:
        """Total bytes occupied by the K and V tensors across all layers."""
        if not self._kv_caches:
            return 0
        k0 = self._kv_caches[0][0]
        per_tensor = k0.numel() * k0.element_size()
        return 2 * self.num_layers * per_tensor

    def __repr__(self) -> str:
        mib = self.total_bytes() / (1024 * 1024)
        return (
            f"KVMemoryPool(num_pages={self.num_pages}, page_size={self.page_size}, "
            f"layers={self.num_layers}, kv_heads={self.num_kv_heads}, "
            f"head_dim={self.head_dim}, dtype={self.dtype}, "
            f"free={self.num_free}/{self.num_pages}, total={mib:.1f} MiB)"
        )

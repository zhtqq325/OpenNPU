"""Compiler + Python reference executor for the OpenNPU custom ISA v0.1 slice.

Modules
-------
isa         64 B packet / 128 bit descriptor codec, spec parity checks
ref_exec    bit-exact Python model of the GEMM and decode-ATTN macros
compiler    memory planner, 8x8x8 tiling, ACCUM chains, segmentation, manifest
vectors     RTL test vector emission (mem/desc/pkt/expect/meta, per vector_format.json)
tiny_decoder  one-layer decoder model, int8 quantisation, KV prefill, float golden

The package is deliberately standalone: it is not wired into the ``opennpu``
distribution, does not modify ``isa_v01_rtl/`` and adds no opcode.
"""

__all__ = ["isa", "ref_exec", "compiler", "vectors", "tiny_decoder"]

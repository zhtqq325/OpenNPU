"""One-layer decoder and the single-token decode step compiled to ISA v0.1.

Model (all dimensions are the ones asked for, and all of them are exercised)

    hidden H = 64, heads = 4, head_dim D = 16, FFN = 128, vocab = 128, seq = 8,
    batch = 1, 1 decoder layer, pre-LayerNorm, GELU-free (ReLU) FFN, tied-free
    LM head.

     step                     ISA mapping
    ------------------------  --------------------------------------------------
    LayerNorm 1               host step (no vector op; isa.GAPS "no-vector-op")
    QKV projection 64 -> 192 24 GEMM n-tiles x 8 k-tiles = 192 GEMM packets
    Q / K / V requant         host step (per-channel accumulator -> int8)
    KV append                 host step (no DMA; 64 B memcpy)
    attention (4 heads)      4 ATTN packets, D = 16, S = position + 1
    O projection 64 -> 64    8 x 8 = 64 GEMM packets, residual folded into C
    LayerNorm 2               host step
    FFN up 64 -> 128         16 x 8 = 128 GEMM packets
    ReLU + requant            host step
    FFN down 128 -> 64       8 x 16 = 128 GEMM packets, residual folded into C
    final LayerNorm           host step
    LM head 64 -> 128        16 x 8 = 128 GEMM packets

    644 packets, 81 segments (<= 8 packets / <= 16 descriptors / <= 16 tokens).

Quantisation scheme (recorded in the manifest)

* symmetric int8, zero-point 0, no per-token scaling;
* weights: one scale per output channel (per matrix row of the float weight),
  ``s = max|w_row| / 127``, the weight is stored transposed because the ISA
  addresses B as ``[k][j]``;
* activations: one scale per tensor, ``s = max|x| / 127``, calibrated on the
  prompt + decode token of the float model;
* the attention operand scale is *not* calibrated: it is fixed by the ISA, see
  :func:`attention_scale`.  The macro's softmax temperature is
  ``8192`` raw score units and its Q16 LUT divides the exponent by 8, so with
  ``s_q * s_k = sqrt(D) / 8192`` the fixed-point macro matches a standard
  ``1/sqrt(D)`` softmax.
* the attention output O is an int32 weighted average of int8 V values, so it is
  already in V's quantisation units; the int32 -> int8 pack is therefore
  lossless (every |O| <= 127) and needs no rescale.

Float golden

:func:`float_forward` is the same graph in float64 with a real softmax at
``1/sqrt(D)``; it is the reference the quantised pipeline is measured against.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np

from . import compiler, isa, ref_exec
from .compiler import Attention, HostStep, MatMul, MemoryMap

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
CONFIG = {
    "name": "tiny-decoder-1l",
    "hidden": 64,
    "heads": 4,
    "head_dim": 16,
    "ffn": 128,
    "vocab": 128,
    "seq": 8,
    "batch": 1,
    "layers": 1,
    "lm_head": "tied-free",
}

H = CONFIG["hidden"]
HEADS = CONFIG["heads"]
D = CONFIG["head_dim"]
FFN = CONFIG["ffn"]
VOCAB = CONFIG["vocab"]
SEQ = CONFIG["seq"]
QKV = 3 * H


@dataclass
class ModelWeights:
    embed: np.ndarray
    ln1_g: np.ndarray
    ln1_b: np.ndarray
    ln2_g: np.ndarray
    ln2_b: np.ndarray
    lnf_g: np.ndarray
    lnf_b: np.ndarray
    w_qkv: np.ndarray      # (192, 64)  float, [out][in]
    w_o: np.ndarray        # (64, 64)
    w1: np.ndarray         # (128, 64)
    w2: np.ndarray         # (64, 128)
    w_vocab: np.ndarray    # (128, 64)


def build_model(seed: int = 20240101) -> ModelWeights:
    """Random but transformer-shaped weights (no training, no checkpoint)."""
    rng = np.random.default_rng(seed)

    def dense(out_dim: int, in_dim: int) -> np.ndarray:
        return rng.normal(0.0, 1.0, size=(out_dim, in_dim)) / math.sqrt(in_dim)

    def gain() -> tuple[np.ndarray, np.ndarray]:
        return 1.0 + 0.05 * rng.normal(size=H), 0.05 * rng.normal(size=H)

    g1, b1 = gain()
    g2, b2 = gain()
    gf, bf = gain()
    return ModelWeights(
        embed=rng.normal(0.0, 0.5, size=(VOCAB, H)),
        ln1_g=g1, ln1_b=b1, ln2_g=g2, ln2_b=b2, lnf_g=gf, lnf_b=bf,
        w_qkv=dense(QKV, H), w_o=dense(H, H), w1=dense(FFN, H),
        w2=dense(H, FFN), w_vocab=dense(VOCAB, H),
    )


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------
INT8_MIN, INT8_MAX = -127, 127      # symmetric, -128 is not used


def sym_scale(x: np.ndarray) -> float:
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    return peak / INT8_MAX if peak > 0 else 1.0


def quantize(x: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(np.rint(x / scale), INT8_MIN, INT8_MAX).astype(np.int8)


def dequantize(q: np.ndarray, scale: float) -> np.ndarray:
    return q.astype(np.float64) * scale


def round_half_away(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def layernorm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean()
    var = x.var()
    return (x - mu) / math.sqrt(var + eps) * gamma + beta


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


# ---------------------------------------------------------------------------
# Quantisation specification
# ---------------------------------------------------------------------------
@dataclass
class QuantSpec:
    """Every scale used by the compiled program."""

    s_x: float          # int8 input hidden
    s1: float           # LN1 output / QKV input
    s_attn: float       # Q, K, V int8 (ISA temperature derived)
    s2: float           # LN2 output / FFN input
    s_h: float          # FFN hidden
    s3: float           # final LN output / LM-head input
    w_qkv: np.ndarray   # per output channel (192,)
    w_o: np.ndarray     # (64,)
    w1: np.ndarray      # (128,)
    w2: np.ndarray      # (64,)
    w_vocab: np.ndarray  # (128,)
    policy: str = "balanced"
    clipped: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "scheme": "symmetric int8, zero-point 0, per-output-channel weights, "
                      "per-tensor activations",
            "int8_range": [INT8_MIN, INT8_MAX],
            "activation_scales": {
                "x": self.s_x, "ln1": self.s1, "attn_qkv": self.s_attn,
                "ln2": self.s2, "ffn_hidden": self.s_h, "lnf": self.s3,
            },
            "attention_scale_policy": self.policy,
            "weight_scales": {
                "qkv": [float(v) for v in self.w_qkv],
                "o": [float(v) for v in self.w_o],
                "ffn_up": [float(v) for v in self.w1],
                "ffn_down": [float(v) for v in self.w2],
                "vocab": [float(v) for v in self.w_vocab],
            },
            "clipped_fraction": self.clipped,
        }


def attention_scale(policy: str, kv_peak: float, d: int = D) -> float:
    """Pick the shared Q/K scale so that the macro's fixed temperature matches.

    The macro computes ``w = LUT[min(63, (m - score) >> 10)]`` with
    ``LUT[u] = 2^16 * exp(-u/8)``, i.e. ``w ~ exp(-(m - score) / 8192)`` on raw
    integer scores.  A standard scaled-dot-product softmax wants
    ``exp(-(m_f - score_f))`` with ``score_f = s_q s_k score / sqrt(d)``, so the
    two agree when ``s_q * s_k = sqrt(d) / 8192``.

    * ``balanced`` -- ``s_q = s_k = sqrt(sqrt(d)/8192)``: exact temperature
      match, both operands share the quantisation grid.
    * ``kv-calibrated`` -- keep K/V on their calibrated grid
      (``s_k = max|kv| / 127``) and let Q absorb the constraint: better K/V
      resolution, but Q can clip badly.
    """
    constraint = math.sqrt(d) / 8192.0
    if policy == "balanced":
        return math.sqrt(constraint)
    if policy == "kv-calibrated":
        s_k = kv_peak / INT8_MAX if kv_peak > 0 else 1.0
        return constraint / s_k
    raise ValueError(f"unknown attention scale policy {policy!r}")


def quantize_weights(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-output-channel symmetric int8. Returns (int8 matrix, scales)."""
    scales = np.maximum(np.max(np.abs(w), axis=1), 1e-12) / INT8_MAX
    q = np.clip(np.rint(w / scales[:, None]), INT8_MIN, INT8_MAX).astype(np.int8)
    return q, scales


# ---------------------------------------------------------------------------
# Float reference model
# ---------------------------------------------------------------------------
def prefill_float(model: ModelWeights, tokens: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """KV prefill in the Python reference: returns (k_cache, v_cache) float rows."""
    tokens = list(tokens)
    if not tokens:
        empty = np.zeros((0, H))
        return empty, empty.copy()
    ks, vs = [], []
    for tok in tokens:
        x = model.embed[tok]
        x1 = layernorm(x, model.ln1_g, model.ln1_b)
        qkv = x1 @ model.w_qkv.T
        ks.append(qkv[H:2 * H].copy())
        vs.append(qkv[2 * H:].copy())
    return np.stack(ks), np.stack(vs)


def float_forward(model: ModelWeights, tokens: Sequence[int]) -> dict:
    """Full float64 forward pass of the layer for the last token of `tokens`."""
    tokens = list(tokens)
    ks, vs = prefill_float(model, tokens[:-1])
    x = model.embed[tokens[-1]]

    x1 = layernorm(x, model.ln1_g, model.ln1_b)
    qkv = x1 @ model.w_qkv.T
    q, k_now, v_now = qkv[:H], qkv[H:2 * H], qkv[2 * H:]
    k_all = np.concatenate([ks, k_now[None, :]], axis=0)
    v_all = np.concatenate([vs, v_now[None, :]], axis=0)

    heads = []
    for h in range(HEADS):
        qh = q[h * D:(h + 1) * D]
        kh = k_all[:, h * D:(h + 1) * D]
        vh = v_all[:, h * D:(h + 1) * D]
        p = softmax(kh @ qh / math.sqrt(D))
        heads.append(p @ vh)
    attn = np.concatenate(heads)

    y1 = x + attn @ model.w_o.T
    x2 = layernorm(y1, model.ln2_g, model.ln2_b)
    hdn = np.maximum(x2 @ model.w1.T, 0.0)
    y2 = y1 + hdn @ model.w2.T
    x3 = layernorm(y2, model.lnf_g, model.lnf_b)
    logits = x3 @ model.w_vocab.T
    return {
        "x": x, "x1": x1, "qkv": qkv, "q": q, "k": k_now, "v": v_now,
        "k_all": k_all, "v_all": v_all, "attn": attn, "y1": y1,
        "x2": x2, "hidden": hdn, "y2": y2, "x3": x3, "logits": logits,
        "k_cache": k_all[:-1], "v_cache": v_all[:-1],
    }


def calibrate(model: ModelWeights, tokens: Sequence[int], policy: str) -> QuantSpec:
    """Activation ranges from the float model; attention scales from the ISA."""
    ranges = {"x": 0.0, "x1": 0.0, "x2": 0.0, "hidden": 0.0, "x3": 0.0}
    kv_peak = 0.0
    for t in range(1, len(tokens) + 1):
        out = float_forward(model, tokens[:t])
        for key in ranges:
            ranges[key] = max(ranges[key], float(np.max(np.abs(out[key]))))
        kv_peak = max(kv_peak, float(np.max(np.abs(out["k_all"]))),
                      float(np.max(np.abs(out["v_all"]))))

    def scale(peak: float) -> float:
        return peak / INT8_MAX if peak > 0 else 1.0

    q_qkv, s_qkv = quantize_weights(model.w_qkv)
    w_o, s_o = quantize_weights(model.w_o)
    w1, s_1 = quantize_weights(model.w1)
    w2, s_2 = quantize_weights(model.w2)
    wv, s_v = quantize_weights(model.w_vocab)
    return QuantSpec(
        s_x=scale(ranges["x"]), s1=scale(ranges["x1"]),
        s_attn=attention_scale(policy, kv_peak),
        s2=scale(ranges["x2"]), s_h=scale(ranges["hidden"]),
        s3=scale(ranges["x3"]),
        w_qkv=s_qkv, w_o=s_o, w1=s_1, w2=s_2, w_vocab=s_v,
        policy=policy,
    )


# ---------------------------------------------------------------------------
# Buffers and program construction
# ---------------------------------------------------------------------------
@dataclass
class DecodeLayout:
    memmap: MemoryMap
    w_qkv: compiler.Buffer
    w_o: compiler.Buffer
    w1: compiler.Buffer
    w2: compiler.Buffer
    wv: compiler.Buffer
    k_cache: compiler.Buffer
    v_cache: compiler.Buffer
    qkv8: compiler.Buffer
    o32: compiler.Buffer
    o8: compiler.Buffer
    x_in: compiler.Buffer
    x1: compiler.Buffer
    x2: compiler.Buffer
    x3: compiler.Buffer
    h8: compiler.Buffer
    acc_qkv: compiler.Buffer
    acc_o: compiler.Buffer
    acc_up: compiler.Buffer
    acc_down: compiler.Buffer
    acc_logits: compiler.Buffer


def plan_layout() -> DecodeLayout:
    mm = MemoryMap()
    return DecodeLayout(
        memmap=mm,
        w_qkv=mm.alloc("w_qkv_t", H * QKV, align=16, kind="weights"),   # 64 x 192
        w_o=mm.alloc("w_o_t", H * H, align=16, kind="weights"),        # 64 x 64
        w1=mm.alloc("w1_t", H * FFN, align=16, kind="weights"),        # 64 x 128
        w2=mm.alloc("w2_t", FFN * H, align=16, kind="weights"),        # 128 x 64
        wv=mm.alloc("wv_t", H * VOCAB, align=16, kind="weights"),      # 64 x 128
        k_cache=mm.alloc("k_cache", SEQ * H, align=16),
        v_cache=mm.alloc("v_cache", SEQ * H, align=16),
        qkv8=mm.alloc("qkv_i8", QKV, align=16),
        o32=mm.alloc("o_i32", 4 * H, align=16, kind="int32"),
        o8=mm.alloc("o_i8", H, align=16),
        x_in=mm.alloc("x_i8", H, align=16),
        x1=mm.alloc("x1_i8", H, align=16),
        x2=mm.alloc("x2_i8", H, align=16),
        x3=mm.alloc("x3_i8", H, align=16),
        h8=mm.alloc("h_i8", FFN, align=16),
        acc_qkv=mm.alloc("acc_qkv", 4 * QKV, align=16, kind="int32"),
        acc_o=mm.alloc("acc_o", 4 * H, align=16, kind="int32"),
        acc_up=mm.alloc("acc_up", 4 * FFN, align=16, kind="int32"),
        acc_down=mm.alloc("acc_down", 4 * H, align=16, kind="int32"),
        acc_logits=mm.alloc("acc_logits", 4 * VOCAB, align=16, kind="int32"),
    )


def _src(buf: compiler.Buffer, dtype: str, scale: float | Sequence[float]) -> dict:
    node = {"name": buf.name, "addr": buf.addr, "dtype": dtype}
    if isinstance(scale, (list, tuple, np.ndarray)):
        node["scales"] = [float(s) for s in scale]
    else:
        node["scale"] = float(scale)
    return node


def _dst(buf: compiler.Buffer, scale: float) -> dict:
    return {"name": buf.name, "addr": buf.addr, "scale": float(scale)}


def build_program(model: ModelWeights, quant: QuantSpec, tokens: Sequence[int],
                  position: int, layout: DecodeLayout | None = None,
                  policy_note: str = "") -> tuple[compiler.Program, DecodeLayout]:
    """Compile the decode step for `tokens[-1]` at KV position `position`."""
    lay = layout or plan_layout()
    s = quant.s_attn
    ops: list[compiler.Op_] = []

    # LN1 -> QKV projection (192 packets)
    ops.append(HostStep(
        name="ln1", op="layernorm",
        params={
            "n": H,
            "src": _src(lay.x_in, "int8", quant.s_x),
            "dst": _dst(lay.x1, quant.s1),
            "gamma": [float(v) for v in model.ln1_g],
            "beta": [float(v) for v in model.ln1_b],
            "eps": 1e-5,
        },
        note="LayerNorm is not an ISA op (isa.GAPS no-vector-op)",
    ))
    ops.append(MatMul(name="qkv", a=lay.x1, b=lay.w_qkv, c=lay.acc_qkv, n=QKV, k=H,
                      tag="QKV projection"))

    # per-channel accumulator -> int8 QKV, then append K/V row `position`
    ops.append(HostStep(
        name="qkv_requant", op="requant",
        params={
            "n": QKV,
            "src": _src(lay.acc_qkv, "int32", [quant.s1 * v for v in quant.w_qkv]),
            "dst": _dst(lay.qkv8, s),
            "relu": False, "clip": True,
        },
        note="per-output-channel rescale + int8 clamp",
    ))
    ops.append(HostStep(
        name="kv_append_k", op="memcpy",
        params={"src_addr": lay.qkv8.addr + H, "dst_addr": lay.k_cache.addr + position * H,
                "n": H},
        note="no DMA opcode: host copies the new K row into the cache (isa.GAPS)",
    ))
    ops.append(HostStep(
        name="kv_append_v", op="memcpy",
        params={"src_addr": lay.qkv8.addr + 2 * H, "dst_addr": lay.v_cache.addr + position * H,
                "n": H},
        note="no DMA opcode: host copies the new V row into the cache (isa.GAPS)",
    ))

    # one ATTN packet per head (4 packets)
    for h in range(HEADS):
        ops.append(Attention(
            name=f"attn_h{h}",
            q=lay.qkv8.addr + h * D,
            k=lay.k_cache.addr + h * D,
            v=lay.v_cache.addr + h * D,
            o=lay.o32.addr + 4 * h * D,
            d=D, s=position + 1, stride_k=H, stride_v=H,
            tag=f"head {h}",
        ))

    # int32 O -> int8 A for the output projection (lossless byte pack)
    ops.append(HostStep(
        name="o_pack", op="pack_low_bytes",
        params={"n": H, "src": _src(lay.o32, "int32", s), "dst": _dst(lay.o8, s)},
        note="O is a rounded weighted average of int8 V, so |O| <= 127: the pack is exact",
    ))
    # residual x + O-project output, folded into the accumulator
    ops.append(HostStep(
        name="o_preseed", op="preseed",
        params={
            "n": H,
            "dst": _src(lay.acc_o, "int32", [s * v for v in quant.w_o]),
            "values": _src(lay.x_in, "int8", quant.s_x),
        },
        note="residual add folded into C: ACCUM reads C before accumulating (isa.GAPS no-vector-op)",
    ))
    ops.append(MatMul(name="o_proj", a=lay.o8, b=lay.w_o, c=lay.acc_o, n=H, k=H,
                      preseed=True, tag="output projection + residual"))

    # LN2 -> FFN up (128 packets)
    ops.append(HostStep(
        name="ln2", op="layernorm",
        params={
            "n": H,
            "src": _src(lay.acc_o, "int32", [s * v for v in quant.w_o]),
            "dst": _dst(lay.x2, quant.s2),
            "gamma": [float(v) for v in model.ln2_g],
            "beta": [float(v) for v in model.ln2_b],
            "eps": 1e-5,
        },
        note="LayerNorm 2 (host step)",
    ))
    ops.append(MatMul(name="ffn_up", a=lay.x2, b=lay.w1, c=lay.acc_up, n=FFN, k=H,
                      tag="FFN up projection"))
    ops.append(HostStep(
        name="ffn_relu", op="requant",
        params={
            "n": FFN,
            "src": _src(lay.acc_up, "int32", [quant.s2 * v for v in quant.w1]),
            "dst": _dst(lay.h8, quant.s_h),
            "relu": True, "clip": True,
        },
        note="ReLU + requant (host step)",
    ))
    ops.append(HostStep(
        name="ffn_preseed", op="preseed",
        params={
            "n": H,
            "dst": _src(lay.acc_down, "int32", [quant.s_h * v for v in quant.w2]),
            "values": _src(lay.acc_o, "int32", [s * v for v in quant.w_o]),
        },
        note="second residual (y1) folded into the FFN-down accumulator",
    ))
    ops.append(MatMul(name="ffn_down", a=lay.h8, b=lay.w2, c=lay.acc_down, n=H, k=FFN,
                      preseed=True, tag="FFN down projection + residual"))

    # final LayerNorm -> LM head (128 packets)
    ops.append(HostStep(
        name="lnf", op="layernorm",
        params={
            "n": H,
            "src": _src(lay.acc_down, "int32", [quant.s_h * v for v in quant.w2]),
            "dst": _dst(lay.x3, quant.s3),
            "gamma": [float(v) for v in model.lnf_g],
            "beta": [float(v) for v in model.lnf_b],
            "eps": 1e-5,
        },
        note="final LayerNorm (host step)",
    ))
    ops.append(MatMul(name="logits", a=lay.x3, b=lay.wv, c=lay.acc_logits, n=VOCAB, k=H,
                      tag="LM head"))

    config = dict(CONFIG)
    config.update({
        "decode_token": int(tokens[-1]),
        "kv_position": int(position),
        "prompt_tokens": [int(t) for t in tokens[:-1]],
        "attention_temperature": {
            "raw_units": 8192,
            "score_scale_product": s * s,
            "target": math.sqrt(D) / 8192.0,
            "policy": quant.policy,
        },
    })
    program = compiler.compile_ops(ops, memmap=lay.memmap, config=config,
                                   quant=quant.to_json(), name_prefix="s")
    program.notes = [
        "LayerNorm, residual add, requant, byte pack, KV append and argmax have no "
        "ISA opcode and are emitted as explicit host steps (isa.GAPS).",
        policy_note,
    ]
    problems = compiler.validate_program(program)
    if problems:
        raise compiler.IsaError("program validation failed:\n  " + "\n  ".join(problems))
    return program, lay


# ---------------------------------------------------------------------------
# Host step execution (the non-ISA part of the plan)
# ---------------------------------------------------------------------------
class HostStepError(RuntimeError):
    pass


def _read_src(mem: ref_exec.Memory, node: dict, n: int) -> np.ndarray:
    dtype = node["dtype"]
    addr = int(node["addr"])
    if dtype == "int8":
        raw = np.frombuffer(mem.read_bytes(addr, n), dtype=np.int8).astype(np.float64)
        scales = np.full(n, float(node.get("scale", 1.0)))
    elif dtype == "int32":
        raw = np.array([mem.read_i32(addr + 4 * i) for i in range(n)], dtype=np.float64)
        if "scales" in node:
            scales = np.asarray(node["scales"], dtype=np.float64)
        else:
            scales = np.full(n, float(node.get("scale", 1.0)))
    else:
        raise HostStepError(f"unsupported source dtype {dtype!r}")
    if scales.shape != (n,):
        raise HostStepError(f"{node.get('name')}: {scales.shape[0]} scales for {n} values")
    return raw * scales


def _write_i8(mem: ref_exec.Memory, node: dict, values: np.ndarray) -> None:
    """Quantise to int8 on a single scale or on a per-element scale vector."""
    if "scales" in node:
        scales = np.asarray(node["scales"], dtype=np.float64)
        if scales.shape != values.shape:
            raise HostStepError(f"{node.get('name')}: {scales.shape[0]} scales for "
                                f"{values.shape[0]} values")
    else:
        scales = float(node["scale"])
    q = np.clip(np.rint(values / scales), INT8_MIN, INT8_MAX).astype(np.int8)
    mem.load_bytes(int(node["addr"]), q.tobytes())


def _write_i32(mem: ref_exec.Memory, addr: int, words: Sequence[int]) -> None:
    for i, word in enumerate(words):
        mem.load_bytes(addr + 4 * i, int(word).to_bytes(4, "little", signed=False))


def apply_host_step(mem: ref_exec.Memory, step: dict) -> dict:
    """Execute one host step; returns a small trace dict."""
    op = step["op"]
    n = int(step.get("n", 0))
    if op == "layernorm":
        x = _read_src(mem, step["src"], n)
        y = layernorm(x, np.asarray(step["gamma"]), np.asarray(step["beta"]),
                      float(step.get("eps", 1e-5)))
        _write_i8(mem, step["dst"], y)
        return {"op": op, "n": n, "mean": float(x.mean()), "scale": float(step["dst"]["scale"])}
    if op == "requant":
        x = _read_src(mem, step["src"], n)
        if step.get("relu"):
            x = np.maximum(x, 0.0)
        _write_i8(mem, step["dst"], x)
        trace = {"op": op, "n": n}
        if "scale" in step["dst"]:
            trace["scale"] = float(step["dst"]["scale"])
        else:
            trace["scales"] = len(step["dst"]["scales"])
        return trace
    if op == "preseed":
        values = _read_src(mem, step["values"], n)
        scales = np.asarray(step["dst"]["scales"] if "scales" in step["dst"] else
                            [step["dst"]["scale"]] * n, dtype=np.float64)
        acc = np.rint(values / scales).astype(np.int64)
        for i, v in enumerate(acc):
            mem.write_u32(int(step["dst"]["addr"]) + 4 * i, int(v) & 0xFFFF_FFFF)
        return {"op": op, "n": n}
    if op == "pack_low_bytes":
        addr = int(step["src"]["addr"])
        values = [mem.read_u32(addr + 4 * i) for i in range(n)]
        signed = [v - (1 << 32) if v & 0x8000_0000 else v for v in values]
        if any(v < -128 or v > 127 for v in signed):
            raise HostStepError("int32 -> int8 pack would lose bits (|O| > 127)")
        mem.load_bytes(int(step["dst"]["addr"]), bytes(v & 0xFF for v in signed))
        return {"op": op, "n": n}
    if op == "memcpy":
        payload = mem.read_bytes(int(step["src_addr"]), n)
        mem.load_bytes(int(step["dst_addr"]), payload)
        return {"op": op, "n": n}
    if op == "slot_init":
        # v0.2 OP35 slot entry: token_id, kv_base, seq_len, state, done_counter
        words = [int(step["token_id"]), int(step["kv_base"]), int(step["seq_len"]),
                 int(step.get("state", 1)), int(step.get("done", 0))]
        _write_i32(mem, int(step["addr"]), words)
        return {"op": op, "slot_count": 1}
    raise HostStepError(f"unknown host op {op!r}")


# ---------------------------------------------------------------------------
# Plan execution
# ---------------------------------------------------------------------------
@dataclass
class PlanRun:
    results: list[ref_exec.SegmentResult]
    host_trace: list[dict]
    snapshots: dict[int, bytes]
    faulted: bool
    error_code: int = 0
    message: str = ""
    admitted: bool = True

    @property
    def ok(self) -> bool:
        return not self.faulted

    @property
    def writes(self) -> list[ref_exec.Write]:
        out: list[ref_exec.Write] = []
        for res in self.results:
            out.extend(res.writes)
        return out


def run_plan(program: compiler.Program, mem: ref_exec.Memory, *,
             attn_override: ref_exec.AttnOverride | None = None,
             snapshot_segments: Iterable[int] = (),
             caps2: int = isa.CAPS2_MODEL,
             isa_level: int = isa.ISA_LEVEL_V03) -> PlanRun:
    """Execute the ordered plan: host steps interleaved with ISA segments.

    Before anything runs, the page's ``required_caps``/``isa_level`` are checked
    against the device (ARCH_v0.2.md 2.8 rule 3).  A rejected page touches neither
    the store nor a single packet -- no host step runs either, so the image is
    genuinely all-or-nothing.
    """
    code = program.header.check(caps2=caps2, isa_level=isa_level)
    if code != isa.Err.NONE:
        missing = isa.caps2_names(program.header.required_caps & ~caps2)
        return PlanRun(results=[], host_trace=[], snapshots={}, faulted=True,
                       error_code=int(code), admitted=False,
                       message=f"page rejected: isa_level=0x{program.header.isa_level:04x} "
                               f"required_caps=0x{program.header.required_caps:08x} "
                               f"missing={missing}")
    snapshots: dict[int, bytes] = {}
    want = set(snapshot_segments)
    results: list[ref_exec.SegmentResult] = []
    host_trace: list[dict] = []
    faulted = False
    error_code = 0
    message = ""
    state = ref_exec.V2State()
    for step in program.steps:
        if step["kind"] == "host":
            host_trace.append(apply_host_step(mem, step))
            continue
        index = int(step["segment"])
        seg = program.segments[index]
        if index in want:
            snapshots[index] = mem.snapshot()
        res = ref_exec.execute_segment(mem, seg.descriptors, seg.packets,
                                       attn_override=attn_override, state=state,
                                       mode=program.isa_level, caps2=caps2)
        results.append(res)
        if res.halted or res.blocked:
            faulted = True
            error_code = res.error_code
            message = res.message
            break
    return PlanRun(results=results, host_trace=host_trace, snapshots=snapshots,
                   faulted=faulted, error_code=error_code, message=message)


# ---------------------------------------------------------------------------
# Memory image
# ---------------------------------------------------------------------------
def load_image(model: ModelWeights, quant: QuantSpec, lay: DecodeLayout,
               kv_k: np.ndarray, kv_v: np.ndarray, x_i8: np.ndarray,
               position: int) -> ref_exec.Memory:
    """Build the 64 KiB pre-state: quantised weights, KV cache, input hidden."""
    mem = ref_exec.Memory()
    w_qkv, _ = quantize_weights(model.w_qkv)
    w_o, _ = quantize_weights(model.w_o)
    w1, _ = quantize_weights(model.w1)
    w2, _ = quantize_weights(model.w2)
    wv, _ = quantize_weights(model.w_vocab)
    # the ISA addresses B as [k][j], so store the transpose
    mem.load_bytes(lay.w_qkv.addr, np.ascontiguousarray(w_qkv.T).tobytes())
    mem.load_bytes(lay.w_o.addr, np.ascontiguousarray(w_o.T).tobytes())
    mem.load_bytes(lay.w1.addr, np.ascontiguousarray(w1.T).tobytes())
    mem.load_bytes(lay.w2.addr, np.ascontiguousarray(w2.T).tobytes())
    mem.load_bytes(lay.wv.addr, np.ascontiguousarray(wv.T).tobytes())
    mem.load_bytes(lay.k_cache.addr, np.ascontiguousarray(kv_k.astype(np.int8)).tobytes())
    mem.load_bytes(lay.v_cache.addr, np.ascontiguousarray(kv_v.astype(np.int8)).tobytes())
    mem.load_bytes(lay.x_in.addr, np.ascontiguousarray(x_i8.astype(np.int8)).tobytes())
    return mem


def quantized_prefill(model: ModelWeights, quant: QuantSpec, tokens: Sequence[int]
                      ) -> tuple[np.ndarray, np.ndarray]:
    """KV prefill of the prompt (Python reference), quantised to int8 rows."""
    ks, vs = prefill_float(model, tokens)
    kq = quantize(ks, quant.s_attn)
    vq = quantize(vs, quant.s_attn)
    return kq, vq


# ---------------------------------------------------------------------------
# Ablation attention models (same operands, different softmax)
# ---------------------------------------------------------------------------
def make_float_attention(s_attn: float, mode: str) -> ref_exec.AttnOverride:
    """Float attention over the *same int8 operands* the macro reads.

    ``mode='std'`` uses the standard ``1/sqrt(D)`` temperature, ``mode='temp'``
    uses the temperature the hardware actually implements (score difference
    divided by 8192).  Both write O back in V's int8 units so the rest of the
    pipeline sees identical inputs -- only the attention weight differs.
    """
    sqrt_d = math.sqrt(D)

    def hook(mem: ref_exec.Memory, desc: isa.AttnDescriptor) -> list[tuple[int, int]]:
        q = np.array([mem.read_i8(desc.base_q + i) for i in range(desc.d)], dtype=np.float64)
        k = np.array([[mem.read_i8(desc.base_k + s * desc.stride_k + i) for i in range(desc.d)]
                      for s in range(desc.s)], dtype=np.float64)
        v = np.array([[mem.read_i8(desc.base_v + s * desc.stride_v + i) for i in range(desc.d)]
                      for s in range(desc.s)], dtype=np.float64)
        raw = k @ q
        if mode == "std":
            scores = raw * (s_attn * s_attn) / sqrt_d
        elif mode == "temp":
            scores = raw / 8192.0
        else:
            raise ValueError(f"unknown attention mode {mode!r}")
        p = softmax(scores)
        out = p @ v                      # in int8 V units
        writes = []
        for d, value in enumerate(out):
            addr = desc.base_o + 4 * d
            mem.write_u32(addr, int(round(float(value))) & 0xFFFF_FFFF)
            writes.append((addr, int(round(float(value))) & 0xFFFF_FFFF))
        return writes

    return hook


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compare(reference: np.ndarray, candidate: np.ndarray) -> dict:
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    err = cand - ref
    denom = float(np.sqrt(np.mean(ref ** 2))) or 1.0
    cos = float(ref @ cand / (np.linalg.norm(ref) * np.linalg.norm(cand) + 1e-30))
    return {
        "max_abs": float(np.max(np.abs(err))),
        "rms": float(np.sqrt(np.mean(err ** 2))),
        "relative_rms": float(np.sqrt(np.mean(err ** 2)) / denom),
        "cosine": cos,
        "top1_match": bool(int(np.argmax(ref)) == int(np.argmax(cand))),
    }


def logits_from_mem(mem: ref_exec.Memory, lay: DecodeLayout, quant: QuantSpec) -> np.ndarray:
    scales = quant.s3 * quant.w_vocab
    return np.array([mem.read_i32(lay.acc_logits.addr + 4 * i) * scales[i] for i in range(VOCAB)])


def attention_from_mem(mem: ref_exec.Memory, lay: DecodeLayout, quant: QuantSpec) -> np.ndarray:
    """O of all heads, dequantised to V's float units (int32 x s_attn)."""
    return np.array([mem.read_i32(lay.o32.addr + 4 * i) * quant.s_attn for i in range(H)])


def clip_fraction(model: ModelWeights, quant: QuantSpec, tokens: Sequence[int]) -> dict:
    """Share of attention operands that saturate the ISA-fixed int8 grid."""
    g = float_forward(model, tokens)
    limit = INT8_MAX * quant.s_attn
    qkv = g["qkv"]
    return {
        "q": float(np.mean(np.abs(qkv[:H]) > limit)),
        "k": float(np.mean(np.abs(qkv[H:2 * H]) > limit)),
        "v": float(np.mean(np.abs(qkv[2 * H:]) > limit)),
        "kv_cache": float(np.mean(np.abs(g["k_all"]) > limit)
                          + np.mean(np.abs(g["v_all"]) > limit)) / 2.0,
        "limit": limit,
    }


# ---------------------------------------------------------------------------
# End-to-end evaluation
# ---------------------------------------------------------------------------
def default_tokens(seed: int, count: int = SEQ) -> list[int]:
    rng = np.random.default_rng(seed + 977)
    return [int(v) for v in rng.integers(0, VOCAB, size=count)]


def run_decode(program: compiler.Program, lay: DecodeLayout, quant: QuantSpec,
               model: ModelWeights, tokens: Sequence[int],
               attn_mode: str = "isa") -> tuple[ref_exec.Memory, PlanRun]:
    """Load the image, execute the plan, return (memory, run)."""
    position = len(tokens) - 1
    kvk, kvv = quantized_prefill(model, quant, tokens[:-1])
    x_i8 = quantize(model.embed[tokens[-1]], quant.s_x)
    mem = load_image(model, quant, lay, kvk, kvv, x_i8, position)
    override = None if attn_mode == "isa" else make_float_attention(quant.s_attn, attn_mode)
    run = run_plan(program, mem, attn_override=override)
    return mem, run


@dataclass
class BuiltStep:
    """Everything needed to run or re-run the compiled decode step."""

    model: ModelWeights
    quant: QuantSpec
    program: compiler.Program
    layout: DecodeLayout
    tokens: list[int]
    golden: dict

    def run(self, attn_mode: str = "isa") -> tuple[ref_exec.Memory, PlanRun]:
        return run_decode(self.program, self.layout, self.quant, self.model,
                          self.tokens, attn_mode)


def prepare(seed: int = 20240101, policy: str = "balanced",
            tokens: Sequence[int] | None = None) -> BuiltStep:
    tokens = list(tokens) if tokens is not None else default_tokens(seed)
    model = build_model(seed)
    quant = calibrate(model, tokens, policy)
    program, lay = build_program(model, quant, tokens, len(tokens) - 1)
    golden = float_forward(model, tokens)
    quant.clipped = clip_fraction(model, quant, tokens)
    return BuiltStep(model=model, quant=quant, program=program, layout=lay,
                     tokens=tokens, golden=golden)


def evaluate(seed: int = 20240101, policy: str = "balanced",
             tokens: Sequence[int] | None = None) -> dict:
    """Compile and execute a decode step, then measure it against the float golden."""
    built = prepare(seed, policy, tokens)
    model, quant, program, lay, golden = (built.model, built.quant, built.program,
                                          built.layout, built.golden)

    runs = {}
    for mode in ("isa", "std", "temp"):
        mem, run = run_decode(program, lay, quant, model, built.tokens, mode)
        if run.faulted:
            bad = [r for r in run.results if r.halted or r.blocked][0]
            raise RuntimeError(f"decode step faulted: {isa.err_name(bad.error_code)}")
        runs[mode] = {
            "logits": logits_from_mem(mem, lay, quant),
            "attn": attention_from_mem(mem, lay, quant),
            "writes": len(run.writes),
            "segments": len(run.results),
            "cycles": sum(r.cycles for r in run.results),
        }

    golden_attn = golden["attn"]
    report = {
        "config": dict(program.config),
        "stats": program.stats(),
        "store": program.memmap.describe(),
        "quant": quant.to_json(),
        "temperature": {
            "raw_units": 8192,
            "score_scale_product": quant.s_attn ** 2,
            "target_product": math.sqrt(D) / 8192.0,
            "mismatch_factor": 8192 * quant.s_attn ** 2 / math.sqrt(D),
            "policy": policy,
        },
        "clipping": quant.clipped,
        "errors": {
            "logits_total_vs_golden": compare(golden["logits"], runs["isa"]["logits"]),
            "logits_quantisation_vs_golden": compare(golden["logits"], runs["std"]["logits"]),
            "logits_isa_vs_float_attn_same_temp": compare(runs["temp"]["logits"], runs["isa"]["logits"]),
            "logits_temperature_gap": compare(runs["std"]["logits"], runs["temp"]["logits"]),
            "attn_total_vs_golden": compare(golden_attn, runs["isa"]["attn"]),
            "attn_lut_vs_float_same_temp": compare(runs["temp"]["attn"], runs["isa"]["attn"]),
            "attn_temperature_gap": compare(golden_attn, runs["temp"]["attn"]),
        },
        "outputs": {
            "golden_logits_head": [float(v) for v in golden["logits"][:8]],
            "hw_logits_head": [float(v) for v in runs["isa"]["logits"][:8]],
            "golden_top1": int(np.argmax(golden["logits"])),
            "hw_top1": int(np.argmax(runs["isa"]["logits"])),
            "golden_top5": [int(v) for v in np.argsort(-golden["logits"])[:5]],
            "hw_top5": [int(v) for v in np.argsort(-runs["isa"]["logits"])[:5]],
        },
        "runtime": {mode: {k: v for k, v in run.items() if k not in ("logits", "attn")}
                    for mode, run in runs.items()},
        "tokens": [int(t) for t in built.tokens],
    }
    return {"program": program, "layout": lay, "quant": quant, "model": model,
            "report": report, "golden": golden, "built": built}


# ===========================================================================
# v0.2: grouped-query attention with an int8 KV cache (ARCH_v0.2.md 2.3/2.4)
#
# The layer is the same one as above (1 decoder layer, hidden 64, FFN 128,
# vocab 128, seq 8, batch 1), but the number of heads, the number of KV heads and
# the head width are configuration, so the GQA ratio can be 2:1 or 8:1.  K/V live
# in a token-major int8 cache that an OP34 `KV_META` record describes, and the
# ATTN packets carry `km_meta_id` + a q/kv head pair instead of four addresses.
# ===========================================================================
@dataclass(frozen=True)
class TinyConfig:
    """One GQA flavour of the tiny decoder layer."""

    name: str
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    ffn: int = 128
    vocab: int = 128
    seq: int = 8
    batch: int = 1
    layers: int = 1

    def __post_init__(self) -> None:
        if self.heads % self.kv_heads:
            raise ValueError(f"{self.heads} query heads are not a multiple of "
                             f"{self.kv_heads} KV heads")
        if self.heads * self.head_dim != self.hidden:
            raise ValueError(f"heads*head_dim = {self.heads * self.head_dim} != hidden "
                             f"{self.hidden}")
        if self.head_dim > isa.ATTN_D_MAX:
            raise ValueError(f"head_dim={self.head_dim} above the macro limit "
                             f"{isa.ATTN_D_MAX}")
        if self.seq > isa.ATTN_S_MAX:
            raise ValueError(f"seq={self.seq} above the macro limit {isa.ATTN_S_MAX}")

    @property
    def q_per_kv(self) -> int:
        return self.heads // self.kv_heads

    @property
    def q_dim(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def qkv_out(self) -> int:
        """Q || K || V width of the fused projection."""
        return self.q_dim + 2 * self.kv_dim

    @property
    def token_stride(self) -> int:
        """Bytes one KV token occupies: K block then V block (token-major)."""
        return 2 * self.kv_dim

    def to_json(self) -> dict:
        return {
            "name": self.name, "hidden": self.hidden, "heads": self.heads,
            "kv_heads": self.kv_heads, "q_per_kv": self.q_per_kv,
            "head_dim": self.head_dim, "ffn": self.ffn, "vocab": self.vocab,
            "seq": self.seq, "batch": self.batch, "layers": self.layers,
            "qkv_out": self.qkv_out, "token_stride": self.token_stride,
            "kv_layout": "token-major: [token][K: Hkv*D][V: Hkv*D]",
        }


#: 4 query heads over 2 KV heads (2:1), D = 16, QKV width 128.
GQA2 = TinyConfig(name="tiny-decoder-1l-gqa2", hidden=64, heads=4, kv_heads=2,
                  head_dim=16)
#: 8 query heads over 1 KV head (8:1), D = 8, QKV width 80.
GQA8 = TinyConfig(name="tiny-decoder-1l-gqa8", hidden=64, heads=8, kv_heads=1,
                  head_dim=8)

GQA_CONFIGS = {"gqa2": GQA2, "gqa8": GQA8}


@dataclass
class GqaWeights:
    cfg: TinyConfig
    embed: np.ndarray
    ln1_g: np.ndarray
    ln1_b: np.ndarray
    ln2_g: np.ndarray
    ln2_b: np.ndarray
    lnf_g: np.ndarray
    lnf_b: np.ndarray
    w_qkv: np.ndarray      # (qkv_out, hidden)
    w_o: np.ndarray        # (hidden, hidden)
    w1: np.ndarray         # (ffn, hidden)
    w2: np.ndarray         # (hidden, ffn)
    w_vocab: np.ndarray    # (vocab, hidden)


def build_gqa_model(cfg: TinyConfig, seed: int = 20240101) -> GqaWeights:
    """Same generator as :func:`build_model`, resized to the GQA geometry."""
    rng = np.random.default_rng(seed)

    def dense(out_dim: int, in_dim: int) -> np.ndarray:
        return rng.normal(0.0, 1.0, size=(out_dim, in_dim)) / math.sqrt(in_dim)

    def gain() -> tuple[np.ndarray, np.ndarray]:
        return 1.0 + 0.05 * rng.normal(size=cfg.hidden), 0.05 * rng.normal(size=cfg.hidden)

    g1, b1 = gain()
    g2, b2 = gain()
    gf, bf = gain()
    return GqaWeights(
        cfg=cfg,
        embed=rng.normal(0.0, 0.5, size=(cfg.vocab, cfg.hidden)),
        ln1_g=g1, ln1_b=b1, ln2_g=g2, ln2_b=b2, lnf_g=gf, lnf_b=bf,
        w_qkv=dense(cfg.qkv_out, cfg.hidden), w_o=dense(cfg.hidden, cfg.hidden),
        w1=dense(cfg.ffn, cfg.hidden), w2=dense(cfg.hidden, cfg.ffn),
        w_vocab=dense(cfg.vocab, cfg.hidden),
    )


# ---------------------------------------------------------------------------
# Float golden
# ---------------------------------------------------------------------------
def gqa_prefill_float(cfg: TinyConfig, model: GqaWeights,
                      tokens: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Float K/V rows of the prompt, shaped (T, kv_dim)."""
    if not tokens:
        empty = np.zeros((0, cfg.kv_dim))
        return empty, empty.copy()
    ks, vs = [], []
    for tok in tokens:
        x1 = layernorm(model.embed[tok], model.ln1_g, model.ln1_b)
        qkv = x1 @ model.w_qkv.T
        ks.append(qkv[cfg.q_dim:cfg.q_dim + cfg.kv_dim].copy())
        vs.append(qkv[cfg.q_dim + cfg.kv_dim:].copy())
    return np.stack(ks), np.stack(vs)


def gqa_float_forward(cfg: TinyConfig, model: GqaWeights,
                      tokens: Sequence[int]) -> dict:
    """Float64 forward of the layer for the last token of `tokens`."""
    tokens = list(tokens)
    ks, vs = gqa_prefill_float(cfg, model, tokens[:-1])
    x = model.embed[tokens[-1]]
    x1 = layernorm(x, model.ln1_g, model.ln1_b)
    qkv = x1 @ model.w_qkv.T
    q = qkv[:cfg.q_dim]
    k_now = qkv[cfg.q_dim:cfg.q_dim + cfg.kv_dim]
    v_now = qkv[cfg.q_dim + cfg.kv_dim:]
    k_all = np.concatenate([ks, k_now[None, :]], axis=0)
    v_all = np.concatenate([vs, v_now[None, :]], axis=0)

    d = cfg.head_dim
    heads = []
    for h in range(cfg.heads):
        kv = h // cfg.q_per_kv
        qh = q[h * d:(h + 1) * d]
        kh = k_all[:, kv * d:(kv + 1) * d]
        vh = v_all[:, kv * d:(kv + 1) * d]
        heads.append(softmax(kh @ qh / math.sqrt(d)) @ vh)
    attn = np.concatenate(heads)

    y1 = x + attn @ model.w_o.T
    x2 = layernorm(y1, model.ln2_g, model.ln2_b)
    hdn = np.maximum(x2 @ model.w1.T, 0.0)
    y2 = y1 + hdn @ model.w2.T
    x3 = layernorm(y2, model.lnf_g, model.lnf_b)
    logits = x3 @ model.w_vocab.T
    return {
        "x": x, "x1": x1, "qkv": qkv, "q": q, "k": k_now, "v": v_now,
        "k_all": k_all, "v_all": v_all, "attn": attn, "y1": y1,
        "x2": x2, "hidden": hdn, "y2": y2, "x3": x3, "logits": logits,
    }


# ---------------------------------------------------------------------------
# Quantisation: per-head int8 K/V, ISA-fixed Q grid
# ---------------------------------------------------------------------------
@dataclass
class QuantSpecV2:
    """Every scale the v0.2 program uses (all K/V scales are per KV head)."""

    s_x: float
    s1: float
    s2: float
    s_h: float
    s3: float
    s_q: float
    k_scale: np.ndarray      # (kv_heads,)
    v_scale: np.ndarray      # (kv_heads,)
    s_o: float               # attention output grid (max v_scale)
    w_qkv: np.ndarray
    w_o: np.ndarray
    w1: np.ndarray
    w2: np.ndarray
    w_vocab: np.ndarray
    policy: str = "balanced"
    clipped: dict = field(default_factory=dict)

    @property
    def temperature_product(self) -> float:
        return self.s_q * float(self.k_scale[0])

    def to_json(self) -> dict:
        return {
            "scheme": "symmetric int8, zero-point 0, per-output-channel weights, "
                      "per-tensor activations, per-KV-head K/V scales (bf16 words)",
            "int8_range": [INT8_MIN, INT8_MAX],
            "activation_scales": {
                "x": self.s_x, "ln1": self.s1, "ln2": self.s2,
                "ffn_hidden": self.s_h, "lnf": self.s3, "attn_o": self.s_o,
            },
            "kv_scales": {
                "k": [float(v) for v in self.k_scale],
                "v": [float(v) for v in self.v_scale],
                "q": self.s_q,
                "k_zero_point": 0, "v_zero_point": 0,
            },
            "attention_scale_policy": self.policy,
            "weight_scales": {
                "qkv": [float(v) for v in self.w_qkv],
                "o": [float(v) for v in self.w_o],
                "ffn_up": [float(v) for v in self.w1],
                "ffn_down": [float(v) for v in self.w2],
                "vocab": [float(v) for v in self.w_vocab],
            },
            "clipped_fraction": self.clipped,
        }


def calibrate_v2(cfg: TinyConfig, model: GqaWeights, tokens: Sequence[int],
                 policy: str = "balanced") -> QuantSpecV2:
    """Activation ranges from the float model, K/V grids from the ISA + peaks.

    The macro's temperature is a global constant, so K's grid cannot differ per
    head: ``k_scale`` is one value (bf16-rounded) and Q absorbs the constraint
    (``s_q = sqrt(D)/(8192*k_scale)``, computed from the *decoded* bf16 value, so
    the product is exact).  V never enters the score, so its grid is free and is
    chosen per KV head; that is the per-head scale OP34 carries.
    """
    if policy != "balanced":
        raise ValueError(f"v0.2 supports the 'balanced' policy only, got {policy!r}")
    ranges = {"x": 0.0, "x1": 0.0, "x2": 0.0, "hidden": 0.0, "x3": 0.0}
    v_peak = np.zeros(cfg.kv_heads)
    for t in range(1, len(tokens) + 1):
        out = gqa_float_forward(cfg, model, tokens[:t])
        for key in ranges:
            ranges[key] = max(ranges[key], float(np.max(np.abs(out[key]))))
        v_all = out["v_all"]
        for h in range(cfg.kv_heads):
            block = v_all[:, h * cfg.head_dim:(h + 1) * cfg.head_dim]
            v_peak[h] = max(v_peak[h], float(np.max(np.abs(block))))

    def scale(peak: float) -> float:
        return peak / INT8_MAX if peak > 0 else 1.0

    constraint = math.sqrt(cfg.head_dim) / 8192.0
    k_scale = isa.to_bf16(math.sqrt(constraint))
    v_scale = np.array([isa.to_bf16(scale(p)) for p in v_peak])
    q_qkv, s_qkv = quantize_weights(model.w_qkv)
    w_o, s_o = quantize_weights(model.w_o)
    w1, s_1 = quantize_weights(model.w1)
    w2, s_2 = quantize_weights(model.w2)
    wv, s_v = quantize_weights(model.w_vocab)
    return QuantSpecV2(
        s_x=scale(ranges["x"]), s1=scale(ranges["x1"]), s2=scale(ranges["x2"]),
        s_h=scale(ranges["hidden"]), s3=scale(ranges["x3"]),
        s_q=constraint / k_scale,
        k_scale=np.full(cfg.kv_heads, k_scale),
        v_scale=v_scale, s_o=float(np.max(v_scale)),
        w_qkv=s_qkv, w_o=s_o, w1=s_1, w2=s_2, w_vocab=s_v, policy=policy,
    )


def gqa_quantized_kv(cfg: TinyConfig, model: GqaWeights, quant: QuantSpecV2,
                     tokens: Sequence[int]) -> np.ndarray:
    """Token-major int8 KV image: row = [K0..K(Hkv-1) | V0..V(Hkv-1)], D each."""
    ks, vs = gqa_prefill_float(cfg, model, tokens)
    rows = np.zeros((len(tokens), cfg.token_stride), dtype=np.int8)
    for t in range(len(tokens)):
        for h in range(cfg.kv_heads):
            sl = slice(h * cfg.head_dim, (h + 1) * cfg.head_dim)
            rows[t, sl] = quantize(ks[t, sl], float(quant.k_scale[h]))
            voff = cfg.kv_dim + h * cfg.head_dim
            rows[t, voff:voff + cfg.head_dim] = quantize(vs[t, sl], float(quant.v_scale[h]))
    return rows


# ---------------------------------------------------------------------------
# Memory layout and program construction
# ---------------------------------------------------------------------------
@dataclass
class GqaLayout:
    memmap: MemoryMap
    w_qkv: compiler.Buffer
    w_o: compiler.Buffer
    w1: compiler.Buffer
    w2: compiler.Buffer
    wv: compiler.Buffer
    kv_cache: compiler.Buffer
    slots: compiler.Buffer
    qkv8: compiler.Buffer
    o32: compiler.Buffer
    o8: compiler.Buffer
    x_in: compiler.Buffer
    x1: compiler.Buffer
    x2: compiler.Buffer
    x3: compiler.Buffer
    h8: compiler.Buffer
    acc_qkv: compiler.Buffer
    acc_o: compiler.Buffer
    acc_up: compiler.Buffer
    acc_down: compiler.Buffer
    acc_logits: compiler.Buffer


def plan_gqa_layout(cfg: TinyConfig) -> GqaLayout:
    mm = MemoryMap()
    return GqaLayout(
        memmap=mm,
        w_qkv=mm.alloc("w_qkv_t", cfg.hidden * cfg.qkv_out, align=16, kind="weights"),
        w_o=mm.alloc("w_o_t", cfg.hidden * cfg.hidden, align=16, kind="weights"),
        w1=mm.alloc("w1_t", cfg.hidden * cfg.ffn, align=16, kind="weights"),
        w2=mm.alloc("w2_t", cfg.ffn * cfg.hidden, align=16, kind="weights"),
        wv=mm.alloc("wv_t", cfg.hidden * cfg.vocab, align=16, kind="weights"),
        kv_cache=mm.alloc("kv_i8", cfg.seq * cfg.token_stride, align=16),
        slots=mm.alloc("slots", isa.SLOT_BYTES, align=32, kind="meta"),
        qkv8=mm.alloc("qkv_i8", cfg.qkv_out, align=16),
        o32=mm.alloc("o_i32", 4 * cfg.q_dim, align=16, kind="int32"),
        o8=mm.alloc("o_i8", cfg.q_dim, align=16),
        x_in=mm.alloc("x_i8", cfg.hidden, align=16),
        x1=mm.alloc("x1_i8", cfg.hidden, align=16),
        x2=mm.alloc("x2_i8", cfg.hidden, align=16),
        x3=mm.alloc("x3_i8", cfg.hidden, align=16),
        h8=mm.alloc("h_i8", cfg.ffn, align=16),
        acc_qkv=mm.alloc("acc_qkv", 4 * cfg.qkv_out, align=16, kind="int32"),
        acc_o=mm.alloc("acc_o", 4 * cfg.hidden, align=16, kind="int32"),
        acc_up=mm.alloc("acc_up", 4 * cfg.ffn, align=16, kind="int32"),
        acc_down=mm.alloc("acc_down", 4 * cfg.hidden, align=16, kind="int32"),
        acc_logits=mm.alloc("acc_logits", 4 * cfg.vocab, align=16, kind="int32"),
    )


def qkv_dst_scales(cfg: TinyConfig, quant: QuantSpecV2) -> list[float]:
    """Per-output-channel int8 grid of the QKV vector: Q, then K, then V."""
    out: list[float] = [quant.s_q] * cfg.q_dim
    for h in range(cfg.kv_heads):
        out.extend([float(quant.k_scale[h])] * cfg.head_dim)
    for h in range(cfg.kv_heads):
        out.extend([float(quant.v_scale[h])] * cfg.head_dim)
    return out


def build_program_v2(cfg: TinyConfig, model: GqaWeights, quant: QuantSpecV2,
                     tokens: Sequence[int], position: int,
                     layout: GqaLayout | None = None) -> tuple[compiler.Program, GqaLayout]:
    """Compile one decode step of the GQA + int8-KV layer."""
    lay = layout or plan_gqa_layout(cfg)
    d = cfg.head_dim
    ops: list[compiler.Op_] = []

    # LN1 -> fused QKV projection (qkv_out / 8 n-tiles x hidden / 8 k-tiles)
    ops.append(HostStep(
        name="ln1", op="layernorm",
        params={
            "n": cfg.hidden,
            "src": _src(lay.x_in, "int8", quant.s_x),
            "dst": _dst(lay.x1, quant.s1),
            "gamma": [float(v) for v in model.ln1_g],
            "beta": [float(v) for v in model.ln1_b],
            "eps": 1e-5,
        },
        note="LayerNorm is not an ISA op (isa.GAPS no-vector-op)",
    ))
    ops.append(MatMul(name="qkv", a=lay.x1, b=lay.w_qkv, c=lay.acc_qkv,
                      n=cfg.qkv_out, k=cfg.hidden, tag="QKV projection (GQA)"))

    # the slot table the OP35 packet points at (batch = 1 slot, 32 B)
    ops.append(HostStep(
        name="slot_init", op="slot_init",
        params={"addr": lay.slots.addr, "token_id": int(tokens[-1]),
                "kv_base": lay.kv_cache.addr, "seq_len": position + 1,
                "state": 1, "done": 0},
        note="OP35 slot entry: token_id, kv_base, seq_len, state, done_counter",
    ))

    # OP34 per KV head (per-head V scale) + one OP35 for the single batch slot
    metas: list[isa.KvMeta] = []
    for h in range(cfg.kv_heads):
        meta = isa.KvMeta(
            meta_id=h + 1,                        # 0 means "no view"
            kv_base=lay.kv_cache.addr,
            token_stride=cfg.token_stride,
            head_stride=d,
            kv_heads=cfg.kv_heads,
            q_per_kv=cfg.q_per_kv,
            seq_len=position + 1,
            k_scale=float(quant.k_scale[h]),
            v_scale=float(quant.v_scale[h]),
            layer_id=0,
            seg_shift=isa.KV_SEG_SHIFT_DEFAULT,
        )
        metas.append(meta)
        ops.append(compiler.Control(name=f"kv_meta_h{h}", record=meta,
                                    tag=f"KV view for kv_head {h}"))
    slots = isa.TokenSlots(slot_count=1, table_addr=lay.slots.addr,
                           step_id=position + 1)
    ops.append(compiler.Control(name="token_slots", record=slots,
                                tag="batch slot table (1 active token)"))

    # int32 accumulator -> int8 Q/K/V on three different grids (per channel)
    ops.append(HostStep(
        name="qkv_requant", op="requant",
        params={
            "n": cfg.qkv_out,
            "src": _src(lay.acc_qkv, "int32", [quant.s1 * v for v in quant.w_qkv]),
            "dst": {"name": lay.qkv8.name, "addr": lay.qkv8.addr,
                    "scales": qkv_dst_scales(cfg, quant)},
            "relu": False, "clip": True,
        },
        note="Q on the ISA-derived grid, K and V on their per-head int8 grids",
    ))
    # KV append: K and V of this token are contiguous in both buffers
    ops.append(HostStep(
        name="kv_append", op="memcpy",
        params={"src_addr": lay.qkv8.addr + cfg.q_dim,
                "dst_addr": lay.kv_cache.addr + position * cfg.token_stride,
                "n": cfg.token_stride},
        note="one 2*Hkv*D copy: K block then V block, token-major (no DMA opcode)",
    ))

    # one ATTN packet per query head; kv_meta_id/kv_head encode the GQA map
    for h in range(cfg.heads):
        kv = h // cfg.q_per_kv
        base_k = lay.kv_cache.addr + kv * d
        ops.append(Attention(
            name=f"attn_h{h}", q=lay.qkv8.addr + h * d,
            k=base_k, v=base_k + cfg.kv_dim,
            o=lay.o32.addr + 4 * h * d,
            d=d, s=position + 1, stride_k=cfg.token_stride, stride_v=cfg.token_stride,
            tag=f"q_head {h} -> kv_head {kv}",
            kv_meta_id=kv + 1, q_head=h, kv_head=kv,
        ))

    # int32 O -> int8 on a shared grid (per-head V dequantisation, <= 0.5 LSB)
    ops.append(HostStep(
        name="o_dequant", op="requant",
        params={
            "n": cfg.q_dim,
            "src": _src(lay.o32, "int32",
                        [float(quant.v_scale[h // cfg.q_per_kv]) for h in range(cfg.heads)
                         for _ in range(d)]),
            "dst": _dst(lay.o8, quant.s_o),
            "relu": False, "clip": True,
        },
        note="V dequantisation: O is an int8 weighted average, so this only rescales",
    ))
    ops.append(HostStep(
        name="o_preseed", op="preseed",
        params={
            "n": cfg.hidden,
            "dst": _src(lay.acc_o, "int32", [quant.s_o * v for v in quant.w_o]),
            "values": _src(lay.x_in, "int8", quant.s_x),
        },
        note="residual add folded into C: ACCUM reads C before accumulating",
    ))
    ops.append(MatMul(name="o_proj", a=lay.o8, b=lay.w_o, c=lay.acc_o,
                      n=cfg.hidden, k=cfg.hidden, preseed=True,
                      tag="output projection + residual"))

    ops.append(HostStep(
        name="ln2", op="layernorm",
        params={
            "n": cfg.hidden,
            "src": _src(lay.acc_o, "int32", [quant.s_o * v for v in quant.w_o]),
            "dst": _dst(lay.x2, quant.s2),
            "gamma": [float(v) for v in model.ln2_g],
            "beta": [float(v) for v in model.ln2_b],
            "eps": 1e-5,
        },
        note="LayerNorm 2 (host step)",
    ))
    ops.append(MatMul(name="ffn_up", a=lay.x2, b=lay.w1, c=lay.acc_up,
                      n=cfg.ffn, k=cfg.hidden, tag="FFN up projection"))
    ops.append(HostStep(
        name="ffn_relu", op="requant",
        params={
            "n": cfg.ffn,
            "src": _src(lay.acc_up, "int32", [quant.s2 * v for v in quant.w1]),
            "dst": _dst(lay.h8, quant.s_h),
            "relu": True, "clip": True,
        },
        note="ReLU + requant (host step)",
    ))
    ops.append(HostStep(
        name="ffn_preseed", op="preseed",
        params={
            "n": cfg.hidden,
            "dst": _src(lay.acc_down, "int32", [quant.s_h * v for v in quant.w2]),
            "values": _src(lay.acc_o, "int32", [quant.s_o * v for v in quant.w_o]),
        },
        note="second residual (y1) folded into the FFN-down accumulator",
    ))
    ops.append(MatMul(name="ffn_down", a=lay.h8, b=lay.w2, c=lay.acc_down,
                      n=cfg.hidden, k=cfg.ffn, preseed=True,
                      tag="FFN down projection + residual"))
    ops.append(HostStep(
        name="lnf", op="layernorm",
        params={
            "n": cfg.hidden,
            "src": _src(lay.acc_down, "int32", [quant.s_h * v for v in quant.w2]),
            "dst": _dst(lay.x3, quant.s3),
            "gamma": [float(v) for v in model.lnf_g],
            "beta": [float(v) for v in model.lnf_b],
            "eps": 1e-5,
        },
        note="final LayerNorm (host step)",
    ))
    ops.append(MatMul(name="logits", a=lay.x3, b=lay.wv, c=lay.acc_logits,
                      n=cfg.vocab, k=cfg.hidden, tag="LM head"))

    header = isa.MirrorHeader(isa_level=isa.ISA_LEVEL_V02,
                              required_caps=isa.CAPS2_GQA_IMAGE, page_id=0)
    config = cfg.to_json()
    config.update({
        "decode_token": int(tokens[-1]),
        "kv_position": int(position),
        "prompt_tokens": [int(t) for t in tokens[:-1]],
        "attention_temperature": {
            "raw_units": 8192,
            "score_scale_product": quant.temperature_product,
            "target_scale_product": math.sqrt(d) / 8192.0,
            "k_scale_bf16": float(quant.k_scale[0]),
            "q_scale": quant.s_q,
            "policy": quant.policy,
        },
        "kv_views": [m.to_json() for m in metas],
        "slot_table": slots.to_json(),
    })
    program = compiler.compile_ops(ops, memmap=lay.memmap, config=config,
                                   quant=quant.to_json(), name_prefix="p", header=header)
    program.header = isa.MirrorHeader(
        isa_level=isa.ISA_LEVEL_V02, required_caps=isa.CAPS2_GQA_IMAGE,
        page_id=0, records=len(program.packets()))
    program.notes = [
        "v0.2 image: OP34 KV_META carries the GQA map and the int8 K/V scales; "
        "OP35 publishes the batch slot table; ATTN packets carry kv_meta_id + "
        "q/kv head instead of per-head K/V addresses.",
        "LayerNorm, residual add, requant, KV append and argmax remain host steps "
        "(isa.GAPS): the slice still has no vector or DMA opcode.",
        "K zero point would cancel exactly in the softmax; V's is applied at the V "
        "read, so the macro output stays in V's int8 units.",
    ]
    problems = compiler.validate_program(program)
    if problems:
        raise compiler.IsaError("program validation failed:\n  " + "\n  ".join(problems))
    return program, lay


# ---------------------------------------------------------------------------
# Image, execution and evaluation
# ---------------------------------------------------------------------------
def load_gqa_image(cfg: TinyConfig, model: GqaWeights, quant: QuantSpecV2,
                   lay: GqaLayout, kv: np.ndarray, x_i8: np.ndarray) -> ref_exec.Memory:
    """The 64 KiB pre-state: weights, int8 KV cache, input hidden, slot table."""
    mem = ref_exec.Memory()
    w_qkv, _ = quantize_weights(model.w_qkv)
    w_o, _ = quantize_weights(model.w_o)
    w1, _ = quantize_weights(model.w1)
    w2, _ = quantize_weights(model.w2)
    wv, _ = quantize_weights(model.w_vocab)
    mem.load_bytes(lay.w_qkv.addr, np.ascontiguousarray(w_qkv.T).tobytes())
    mem.load_bytes(lay.w_o.addr, np.ascontiguousarray(w_o.T).tobytes())
    mem.load_bytes(lay.w1.addr, np.ascontiguousarray(w1.T).tobytes())
    mem.load_bytes(lay.w2.addr, np.ascontiguousarray(w2.T).tobytes())
    mem.load_bytes(lay.wv.addr, np.ascontiguousarray(wv.T).tobytes())
    mem.load_bytes(lay.kv_cache.addr, np.ascontiguousarray(kv.astype(np.int8)).tobytes())
    mem.load_bytes(lay.x_in.addr, np.ascontiguousarray(x_i8.astype(np.int8)).tobytes())
    return mem


def run_gqa_decode(program: compiler.Program, lay: GqaLayout, quant: QuantSpecV2,
                   model: GqaWeights, tokens: Sequence[int],
                   caps2: int = isa.CAPS2_MODEL,
                   isa_level: int = isa.ISA_LEVEL_V03) -> tuple[ref_exec.Memory, PlanRun]:
    cfg = model.cfg
    position = len(tokens) - 1
    kv = gqa_quantized_kv(cfg, model, quant, tokens[:-1])
    x_i8 = quantize(model.embed[tokens[-1]], quant.s_x)
    mem = load_gqa_image(cfg, model, quant, lay, kv, x_i8)
    run = run_plan(program, mem, caps2=caps2, isa_level=isa_level)
    return mem, run


def logits_from_mem_v2(mem: ref_exec.Memory, lay: GqaLayout, quant: QuantSpecV2,
                       cfg: TinyConfig) -> np.ndarray:
    scales = quant.s3 * quant.w_vocab
    return np.array([mem.read_i32(lay.acc_logits.addr + 4 * i) * scales[i]
                     for i in range(cfg.vocab)])


def attention_from_mem_v2(mem: ref_exec.Memory, lay: GqaLayout, quant: QuantSpecV2,
                          cfg: TinyConfig) -> np.ndarray:
    """O of every query head, dequantised with its KV head's V scale."""
    out = []
    for h in range(cfg.heads):
        scale = float(quant.v_scale[h // cfg.q_per_kv])
        for i in range(cfg.head_dim):
            out.append(mem.read_i32(lay.o32.addr + 4 * (h * cfg.head_dim + i)) * scale)
    return np.array(out)


def clipping_v2(cfg: TinyConfig, model: GqaWeights, quant: QuantSpecV2,
                tokens: Sequence[int]) -> dict:
    g = gqa_float_forward(cfg, model, tokens)
    q_limit = INT8_MAX * quant.s_q
    k_limit = INT8_MAX * float(quant.k_scale[0])
    v_limits = INT8_MAX * quant.v_scale
    qkv = g["qkv"]
    v_all = g["v_all"]
    v_clip = 0.0
    for h in range(cfg.kv_heads):
        block = v_all[:, h * cfg.head_dim:(h + 1) * cfg.head_dim]
        v_clip += float(np.mean(np.abs(block) > v_limits[h]))
    return {
        "q": float(np.mean(np.abs(g["q"]) > q_limit)),
        "k": float(np.mean(np.abs(g["k_all"]) > k_limit)),
        "v": float(v_clip / cfg.kv_heads),
        "q_limit": q_limit, "k_limit": k_limit,
        "v_limits": [float(x) for x in v_limits],
        "qkv": float(np.mean(np.abs(qkv) > max(q_limit, k_limit))),
    }


@dataclass
class BuiltGqaStep:
    cfg: TinyConfig
    model: GqaWeights
    quant: QuantSpecV2
    program: compiler.Program
    layout: GqaLayout
    tokens: list[int]
    golden: dict

    def run(self, caps2: int = isa.CAPS2_MODEL,
            isa_level: int = isa.ISA_LEVEL_V03) -> tuple[ref_exec.Memory, PlanRun]:
        return run_gqa_decode(self.program, self.layout, self.quant, self.model,
                              self.tokens, caps2=caps2, isa_level=isa_level)


def prepare_v2(name: str = "gqa2", seed: int = 20240101,
               tokens: Sequence[int] | None = None) -> BuiltGqaStep:
    cfg = GQA_CONFIGS[name]
    tokens = list(tokens) if tokens is not None else default_tokens(seed)
    if len(tokens) > cfg.seq:
        raise ValueError(f"{len(tokens)} tokens, the configured sequence is {cfg.seq}")
    model = build_gqa_model(cfg, seed)
    quant = calibrate_v2(cfg, model, tokens)
    program, lay = build_program_v2(cfg, model, quant, tokens, len(tokens) - 1)
    golden = gqa_float_forward(cfg, model, tokens)
    quant.clipped = clipping_v2(cfg, model, quant, tokens)
    return BuiltGqaStep(cfg=cfg, model=model, quant=quant, program=program,
                        layout=lay, tokens=tokens, golden=golden)


def evaluate_v2(name: str = "gqa2", seed: int = 20240101,
                tokens: Sequence[int] | None = None) -> dict:
    """Compile + execute one GQA/int8-KV decode step and score it vs float."""
    built = prepare_v2(name, seed, tokens)
    cfg, quant, program, lay, golden = (built.cfg, built.quant, built.program,
                                        built.layout, built.golden)
    mem, run = built.run()
    if run.faulted:
        raise RuntimeError(f"{name}: decode step faulted "
                           f"({isa.err_name(run.error_code)}): {run.message}")
    logits = logits_from_mem_v2(mem, lay, quant, cfg)
    attn = attention_from_mem_v2(mem, lay, quant, cfg)
    report = {
        "config": cfg.to_json(),
        "page_header": program.header.to_json(),
        "caps2_model": f"0x{isa.CAPS2_MODEL:08x}",
        "caps2_names": isa.caps2_names(isa.CAPS2_MODEL),
        "stats": program.stats(),
        "store": program.memmap.describe(),
        "quant": quant.to_json(),
        "temperature": {
            "raw_units": 8192,
            "score_scale_product": quant.temperature_product,
            "target_product": math.sqrt(cfg.head_dim) / 8192.0,
            "mismatch_factor": 8192 * quant.temperature_product / math.sqrt(cfg.head_dim),
            "k_scale_bf16": float(quant.k_scale[0]),
        },
        "clipping": quant.clipped,
        "kv": {
            "kv_heads": cfg.kv_heads, "q_per_kv": cfg.q_per_kv,
            "head_dim": cfg.head_dim, "token_stride": cfg.token_stride,
            "cache_bytes": cfg.seq * cfg.token_stride,
            "k_scale": [float(v) for v in quant.k_scale],
            "v_scale": [float(v) for v in quant.v_scale],
        },
        "errors": {
            "logits_vs_golden": compare(golden["logits"], logits),
            "attn_vs_golden": compare(golden["attn"], attn),
        },
        "outputs": {
            "golden_logits_head": [float(v) for v in golden["logits"][:8]],
            "hw_logits_head": [float(v) for v in logits[:8]],
            "golden_top1": int(np.argmax(golden["logits"])),
            "hw_top1": int(np.argmax(logits)),
            "golden_top5": [int(v) for v in np.argsort(-golden["logits"])[:5]],
            "hw_top5": [int(v) for v in np.argsort(-logits)[:5]],
        },
        "runtime": {
            "segments": len(run.results),
            "cycles": sum(r.cycles for r in run.results),
            "writes": len(run.writes),
            "control_packets": sum(r.control_packets for r in run.results),
            "meta_updates": sum(r.meta_updates for r in run.results),
            "host_steps": len(run.host_trace),
        },
        "tokens": [int(t) for t in built.tokens],
    }
    return {"program": program, "layout": lay, "quant": quant, "model": built.model,
            "report": report, "golden": golden, "built": built}


# ===========================================================================
# v0.3: host-step closure -- the whole layer runs as packets
#
# Same GQA + int8-KV layer as v0.2, plus rotary position encoding, with every
# remaining host step replaced by an OP3 micro-op:
#
#   host step (v0.2)            ->  v0.3 packet
#   ---------------------------     -------------------------------------------
#   embedding row copy              V_GATHER  (index word in memory)
#   layernorm x3                    V_LNORM   (gamma/beta as int8 vectors)
#   requant int32 -> int8 x6        V_REQUANT (per-channel f32 scale table)
#   preseed corpus (residual add)   V_REQUANT addend lane / V_ADD
#   kv_append memcpy                V_COPY
#   argmax                          V_ARGMAX
#   (new) rope on Q and K           V_ROPE    (Q15 cos/sin table)
#
# A page is one decode step; running eight pages back to back turns the prompt
# prefill into ISA work too, so nothing outside the ISA touches the activations.
# ===========================================================================
@dataclass
class QuantSpecV3(QuantSpecV2):
    """v0.2 scales plus the two extra activation grids v0.3 needs."""

    s_y1: float = 1.0              # residual output of the attention block
    s_y2: float = 1.0              # residual output of the FFN block
    ln_scales: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        base = super().to_json()
        base["activation_scales"].update({"y1": self.s_y1, "y2": self.s_y2})
        base["ln_operand_scales"] = {k: float(v) for k, v in self.ln_scales.items()}
        base["rope"] = {"table": "Q15 int16 (cos, sin) per (position, pair)",
                        "theta_base": ROPE_THETA, "rounding": "half away from zero"}
        return base


ROPE_THETA = 10000.0


def rope_angles(cfg: TinyConfig, pos: int) -> list[tuple[float, float]]:
    """(cos, sin) of the D/2 rotary pairs at `pos` (float, for the golden)."""
    pairs = cfg.head_dim // 2
    out = []
    for j in range(pairs):
        angle = pos * (ROPE_THETA ** (-2.0 * j / cfg.head_dim))
        out.append((math.cos(angle), math.sin(angle)))
    return out


def rope_float(vec: np.ndarray, cfg: TinyConfig, pos: int) -> np.ndarray:
    """Rotate one head's D-wide float vector (reference for the golden)."""
    out = np.array(vec, dtype=np.float64, copy=True)
    for j, (c, s) in enumerate(rope_angles(cfg, pos)):
        a, b = vec[2 * j], vec[2 * j + 1]
        out[2 * j] = a * c - b * s
        out[2 * j + 1] = a * s + b * c
    return out


def rope_table(cfg: TinyConfig) -> np.ndarray:
    """(seq, D/2) int32 rows: low 16 = cos Q15, high 16 = sin Q15."""
    pairs = cfg.head_dim // 2
    table = np.zeros((cfg.seq, pairs), dtype=np.uint32)
    for pos in range(cfg.seq):
        for j, (c, s) in enumerate(rope_angles(cfg, pos)):
            cos_q = int(round(c * 32767.0)) & 0xFFFF
            sin_q = int(round(s * 32767.0)) & 0xFFFF
            table[pos, j] = np.uint32(cos_q | sin_q << 16)
    return table


def gqa_float_forward_v3(cfg: TinyConfig, model: GqaWeights,
                         tokens: Sequence[int]) -> dict:
    """Float golden of the v0.3 layer: v0.2 plus RoPE on Q and on every cached K."""
    tokens = list(tokens)
    if not tokens:
        raise ValueError("need at least one token")
    ks, vs = [], []
    for pos, tok in enumerate(tokens[:-1]):
        x1 = layernorm(model.embed[tok], model.ln1_g, model.ln1_b)
        qkv = x1 @ model.w_qkv.T
        ks.append(_rope_rows(qkv[cfg.q_dim:cfg.q_dim + cfg.kv_dim], cfg, pos))
        vs.append(qkv[cfg.q_dim + cfg.kv_dim:].copy())
    x = model.embed[tokens[-1]]
    x1 = layernorm(x, model.ln1_g, model.ln1_b)
    qkv = x1 @ model.w_qkv.T
    pos = len(tokens) - 1
    q = _rope_rows(qkv[:cfg.q_dim], cfg, pos)
    k_now = _rope_rows(qkv[cfg.q_dim:cfg.q_dim + cfg.kv_dim], cfg, pos)
    v_now = qkv[cfg.q_dim + cfg.kv_dim:]
    k_all = np.concatenate([np.stack(ks) if ks else np.zeros((0, cfg.kv_dim)), k_now[None, :]])
    v_all = np.concatenate([np.stack(vs) if vs else np.zeros((0, cfg.kv_dim)), v_now[None, :]])

    d = cfg.head_dim
    heads = []
    for h in range(cfg.heads):
        kv = h // cfg.q_per_kv
        qh = q[h * d:(h + 1) * d]
        kh = k_all[:, kv * d:(kv + 1) * d]
        vh = v_all[:, kv * d:(kv + 1) * d]
        heads.append(softmax(kh @ qh / math.sqrt(d)) @ vh)
    attn = np.concatenate(heads)
    y1 = x + attn @ model.w_o.T
    x2 = layernorm(y1, model.ln2_g, model.ln2_b)
    hdn = np.maximum(x2 @ model.w1.T, 0.0)
    y2 = y1 + hdn @ model.w2.T
    x3 = layernorm(y2, model.lnf_g, model.lnf_b)
    logits = x3 @ model.w_vocab.T
    return {
        "x": x, "x1": x1, "qkv": qkv, "q": q, "k": k_now, "v": v_now,
        "k_all": k_all, "v_all": v_all, "attn": attn, "y1": y1, "x2": x2,
        "hidden": hdn, "y2": y2, "x3": x3, "logits": logits,
    }


def _rope_rows(vec: np.ndarray, cfg: TinyConfig, pos: int) -> np.ndarray:
    """Rotate every head slice of a (heads*D,) float vector."""
    out = np.array(vec, dtype=np.float64, copy=True)
    d = cfg.head_dim
    for h in range(len(vec) // d):
        out[h * d:(h + 1) * d] = rope_float(vec[h * d:(h + 1) * d], cfg, pos)
    return out


def calibrate_v3(cfg: TinyConfig, model: GqaWeights, tokens: Sequence[int],
                 policy: str = "balanced") -> QuantSpecV3:
    """v0.2 calibration plus the residual grids and the int8 LN operands."""
    if policy != "balanced":
        raise ValueError(f"v0.3 supports the 'balanced' policy only, got {policy!r}")
    ranges = {"x": 0.0, "x1": 0.0, "y1": 0.0, "x2": 0.0, "hidden": 0.0, "y2": 0.0, "x3": 0.0}
    v_peak = np.zeros(cfg.kv_heads)
    for t in range(1, len(tokens) + 1):
        out = gqa_float_forward_v3(cfg, model, tokens[:t])
        for key in ranges:
            ranges[key] = max(ranges[key], float(np.max(np.abs(out[key]))))
        for h in range(cfg.kv_heads):
            block = out["v_all"][:, h * cfg.head_dim:(h + 1) * cfg.head_dim]
            v_peak[h] = max(v_peak[h], float(np.max(np.abs(block))))

    def scale(peak: float) -> float:
        return peak / INT8_MAX if peak > 0 else 1.0

    constraint = math.sqrt(cfg.head_dim) / 8192.0
    k_scale = isa.to_bf16(math.sqrt(constraint))
    v_scale = np.array([isa.to_bf16(scale(p)) for p in v_peak])
    q_qkv, s_qkv = quantize_weights(model.w_qkv)
    w_o, s_o = quantize_weights(model.w_o)
    w1, s_1 = quantize_weights(model.w1)
    w2, s_2 = quantize_weights(model.w2)
    wv, s_v = quantize_weights(model.w_vocab)
    ln_scales = {}
    for name, gamma, beta in (("ln1", model.ln1_g, model.ln1_b),
                              ("ln2", model.ln2_g, model.ln2_b),
                              ("lnf", model.lnf_g, model.lnf_b)):
        ln_scales[f"{name}_gamma"] = scale(float(np.max(np.abs(gamma))))
        ln_scales[f"{name}_beta"] = scale(float(np.max(np.abs(beta))))
    return QuantSpecV3(
        s_x=scale(ranges["x"]), s1=scale(ranges["x1"]), s2=scale(ranges["x2"]),
        s_h=scale(ranges["hidden"]), s3=scale(ranges["x3"]),
        s_q=constraint / k_scale,
        k_scale=np.full(cfg.kv_heads, k_scale),
        v_scale=v_scale, s_o=float(np.max(v_scale)),
        w_qkv=s_qkv, w_o=s_o, w1=s_1, w2=s_2, w_vocab=s_v, policy=policy,
        s_y1=scale(ranges["y1"]), s_y2=scale(ranges["y2"]), ln_scales=ln_scales,
    )


@dataclass
class GqaLayoutV3(GqaLayout):
    embed: compiler.Buffer = None
    y1: compiler.Buffer = None
    y2: compiler.Buffer = None
    next_token: compiler.Buffer = None
    token_buf: compiler.Buffer = None
    rope_tab: compiler.Buffer = None
    ln1_p: compiler.Buffer = None
    ln2_p: compiler.Buffer = None
    lnf_p: compiler.Buffer = None
    qkv_wscale: compiler.Buffer = None
    attn_wscale: compiler.Buffer = None
    o_wscale: compiler.Buffer = None
    up_wscale: compiler.Buffer = None
    down_wscale: compiler.Buffer = None
    vocab_wscale: compiler.Buffer = None


def plan_gqa_layout_v3(cfg: TinyConfig) -> GqaLayoutV3:
    mm = MemoryMap()
    lay = GqaLayoutV3(
        memmap=mm,
        w_qkv=mm.alloc("w_qkv_t", cfg.hidden * cfg.qkv_out, align=16, kind="weights"),
        w_o=mm.alloc("w_o_t", cfg.hidden * cfg.hidden, align=16, kind="weights"),
        w1=mm.alloc("w1_t", cfg.hidden * cfg.ffn, align=16, kind="weights"),
        w2=mm.alloc("w2_t", cfg.ffn * cfg.hidden, align=16, kind="weights"),
        wv=mm.alloc("wv_t", cfg.hidden * cfg.vocab, align=16, kind="weights"),
        embed=mm.alloc("embed_t", cfg.vocab * cfg.hidden, align=16, kind="weights"),
        kv_cache=mm.alloc("kv_i8", cfg.seq * cfg.token_stride, align=16),
        slots=mm.alloc("slots", isa.SLOT_BYTES, align=32, kind="meta"),
        qkv8=mm.alloc("qkv_i8", cfg.qkv_out, align=16),
        o32=mm.alloc("o_i32", 4 * cfg.q_dim, align=16, kind="int32"),
        o8=mm.alloc("o_i8", cfg.q_dim, align=16),
        x_in=mm.alloc("x_i8", cfg.hidden, align=16),
        x1=mm.alloc("x1_i8", cfg.hidden, align=16),
        x2=mm.alloc("x2_i8", cfg.hidden, align=16),
        x3=mm.alloc("x3_i8", cfg.hidden, align=16),
        h8=mm.alloc("h_i8", cfg.ffn, align=16),
        y1=mm.alloc("y1_i8", cfg.hidden, align=16),
        y2=mm.alloc("y2_i8", cfg.hidden, align=16),
        next_token=mm.alloc("next_tok", 4 * cfg.vocab, align=16, kind="int32"),
        token_buf=mm.alloc("tok_buf", 4 * cfg.seq, align=4, kind="int32"),
        rope_tab=mm.alloc("rope_q15", cfg.seq * (cfg.head_dim // 2) * 4, align=4, kind="meta"),
        ln1_p=mm.alloc("ln1_p", 2 * cfg.hidden, align=16),
        ln2_p=mm.alloc("ln2_p", 2 * cfg.hidden, align=16),
        lnf_p=mm.alloc("lnf_p", 2 * cfg.hidden, align=16),
        qkv_wscale=mm.alloc("qkv_ws", 4 * cfg.qkv_out, align=16, kind="f32"),
        attn_wscale=mm.alloc("attn_ws", 4 * cfg.q_dim, align=16, kind="f32"),
        o_wscale=mm.alloc("o_ws", 4 * cfg.hidden, align=16, kind="f32"),
        up_wscale=mm.alloc("up_ws", 4 * cfg.ffn, align=16, kind="f32"),
        down_wscale=mm.alloc("down_ws", 4 * cfg.hidden, align=16, kind="f32"),
        vocab_wscale=mm.alloc("vocab_ws", 4 * cfg.vocab, align=16, kind="f32"),
        acc_qkv=mm.alloc("acc_qkv", 4 * cfg.qkv_out, align=16, kind="int32"),
        acc_o=mm.alloc("acc_o", 4 * cfg.hidden, align=16, kind="int32"),
        acc_up=mm.alloc("acc_up", 4 * cfg.ffn, align=16, kind="int32"),
        acc_down=mm.alloc("acc_down", 4 * cfg.hidden, align=16, kind="int32"),
        acc_logits=mm.alloc("acc_logits", 4 * cfg.vocab, align=16, kind="int32"),
    )
    return lay


def _vpu(name: str, micro: isa.VpuMicro, *, src: int, aux: int, dst: int, count: int,
         s_src: float = 1.0, s_aux: float = 1.0, s_beta: float = 0.0,
         s_dst: float = 1.0, eps: float = 0.0, misc: int = 0,
         stride_src: int = 0, elem: int = 1, tag: str = "") -> compiler.Vpu:
    record = isa.VpuRecord(
        micro=micro,
        desc=isa.VpuDescriptor(src=src, aux=aux, dst=dst, count=count, rows=1,
                               elem=elem, stride_src=stride_src),
        s_src=s_src, s_aux=s_aux, s_beta=s_beta, s_dst=s_dst, eps=eps, misc=misc,
    )
    return compiler.Vpu(name=name, record=record, tag=tag)


def ln_op(name: str, params_addr: int, src: int, dst: int, quant: QuantSpecV3,
          cfg: TinyConfig, s_src: float, s_dst: float, rms: bool = False) -> compiler.Vpu:
    """One LayerNorm/RMSNorm micro-op; gamma and beta are adjacent int8 vectors."""
    s_g = quant.ln_scales[f"{name}_gamma"]
    s_b = quant.ln_scales[f"{name}_beta"]
    return _vpu(name, isa.VpuMicro.LNORM, src=src, aux=params_addr, dst=dst,
                count=cfg.hidden, s_src=s_src, s_aux=s_g, s_beta=s_b,
                s_dst=s_dst, eps=1e-5,
                misc=isa.MISC_LNORM_RMS if rms else 0,
                tag=f"{'RMSNorm' if rms else 'LayerNorm'} on int8 vectors "
                    f"(gamma/beta int8, s_g={s_g:.3g}, s_b={s_b:.3g})")


def build_program_v3(cfg: TinyConfig, model: GqaWeights, quant: QuantSpecV3,
                     tokens: Sequence[int], position: int,
                     layout: GqaLayoutV3) -> compiler.Program:
    """Compile one decode step with **zero** host steps."""
    lay = layout
    d = cfg.head_dim
    ops: list[compiler.Op_] = []
    tok = int(tokens[position])

    # 1. embedding lookup: dst = embed + token*stride, token id read from memory
    ops.append(_vpu("embed_gather", isa.VpuMicro.GATHER, src=lay.embed.addr, aux=0,
                    dst=lay.x_in.addr, count=cfg.hidden, stride_src=cfg.hidden,
                    misc=(lay.token_buf.addr + 4 * position) << isa.MISC_IDX_ADDR_SHIFT,
                    tag=f"row {tok} of the embedding table (index word in memory)"))
    # 2. LayerNorm 1
    ops.append(ln_op("ln1", lay.ln1_p.addr, lay.x_in.addr, lay.x1.addr, quant, cfg,
                     quant.s_x, quant.s1))
    # 3. fused QKV projection
    ops.append(MatMul(name="qkv", a=lay.x1, b=lay.w_qkv, c=lay.acc_qkv,
                      n=cfg.qkv_out, k=cfg.hidden, tag="QKV projection (GQA)"))
    # 4. Q: requant to the ISA grid, then rotate at this position
    ops.append(_vpu("q_requant", isa.VpuMicro.REQUANT, src=lay.acc_qkv.addr,
                    aux=lay.qkv_wscale.addr, dst=lay.qkv8.addr, count=cfg.q_dim,
                    s_aux=0.0, s_dst=quant.s_q,
                    tag="int32 accumulator -> int8 Q (per-channel scale table)"))
    ops.append(_vpu("q_rope", isa.VpuMicro.ROPE, src=lay.qkv8.addr,
                    aux=lay.rope_tab.addr + position * (d // 2) * 4,
                    dst=lay.qkv8.addr, count=cfg.q_dim,
                    misc=(d // 2) << isa.MISC_ROPE_PAIRS_SHIFT,
                    tag=f"RoPE on Q at position {position} (Q15 table)"))
    # 5. K/L per KV head (per-head int8 grids), K rotated before it is cached
    for h in range(cfg.kv_heads):
        off = cfg.q_dim + h * d
        ops.append(_vpu(f"k_requant_h{h}", isa.VpuMicro.REQUANT,
                        src=lay.acc_qkv.addr + 4 * off,
                        aux=lay.qkv_wscale.addr + 4 * off,
                        dst=lay.qkv8.addr + off, count=d, s_dst=float(quant.k_scale[h]),
                        tag=f"K of kv_head {h} on its int8 grid"))
    ops.append(_vpu("k_rope", isa.VpuMicro.ROPE, src=lay.qkv8.addr + cfg.q_dim,
                    aux=lay.rope_tab.addr + position * (d // 2) * 4,
                    dst=lay.qkv8.addr + cfg.q_dim, count=cfg.kv_dim,
                    misc=(d // 2) << isa.MISC_ROPE_PAIRS_SHIFT,
                    tag=f"RoPE on K at position {position}, before it enters the cache"))
    for h in range(cfg.kv_heads):
        off = cfg.q_dim + cfg.kv_dim + h * d
        ops.append(_vpu(f"v_requant_h{h}", isa.VpuMicro.REQUANT,
                        src=lay.acc_qkv.addr + 4 * off,
                        aux=lay.qkv_wscale.addr + 4 * off,
                        dst=lay.qkv8.addr + off, count=d, s_dst=float(quant.v_scale[h]),
                        tag=f"V of kv_head {h} on its per-head grid"))
    # 6. KV append (K block then V block, token-major)
    ops.append(_vpu("kv_append", isa.VpuMicro.COPY, src=lay.qkv8.addr + cfg.q_dim,
                    aux=0, dst=lay.kv_cache.addr + position * cfg.token_stride,
                    count=cfg.token_stride,
                    tag="one 2*Hkv*D copy, no DMA opcode needed"))

    # 7. OP34 / OP35 (same records as v0.2)
    metas: list[isa.KvMeta] = []
    for h in range(cfg.kv_heads):
        meta = isa.KvMeta(
            meta_id=h + 1, kv_base=lay.kv_cache.addr, token_stride=cfg.token_stride,
            head_stride=d, kv_heads=cfg.kv_heads, q_per_kv=cfg.q_per_kv,
            seq_len=position + 1, k_scale=float(quant.k_scale[h]),
            v_scale=float(quant.v_scale[h]), layer_id=0,
            seg_shift=isa.KV_SEG_SHIFT_DEFAULT,
        )
        metas.append(meta)
        ops.append(compiler.Control(name=f"kv_meta_h{h}", record=meta,
                                    tag=f"KV view for kv_head {h}"))
    slots = isa.TokenSlots(slot_count=1, table_addr=lay.slots.addr, step_id=position + 1)
    ops.append(compiler.Control(name="token_slots", record=slots,
                                tag="batch slot table (1 active token)"))
    # the slot payload is written by the first V_REQUANT? no: by V_COPY-free path
    for h in range(cfg.heads):
        kv = h // cfg.q_per_kv
        base_k = lay.kv_cache.addr + kv * d
        ops.append(Attention(
            name=f"attn_h{h}", q=lay.qkv8.addr + h * d, k=base_k, v=base_k + cfg.kv_dim,
            o=lay.o32.addr + 4 * h * d, d=d, s=position + 1,
            stride_k=cfg.token_stride, stride_v=cfg.token_stride,
            tag=f"q_head {h} -> kv_head {kv}",
            kv_meta_id=kv + 1, q_head=h, kv_head=kv,
        ))

    # 8. attention O dequant (per-head V scale) -> O projection -> residual
    ops.append(_vpu("attn_dequant", isa.VpuMicro.REQUANT, src=lay.o32.addr,
                    aux=lay.attn_wscale.addr, dst=lay.o8.addr, count=cfg.q_dim,
                    s_dst=quant.s_o,
                    tag="int32 O -> int8 on the shared attn grid (per-head V scales)"))
    ops.append(MatMul(name="o_proj", a=lay.o8, b=lay.w_o, c=lay.acc_o,
                      n=cfg.hidden, k=cfg.hidden, tag="output projection"))
    ops.append(_vpu("o_residual", isa.VpuMicro.REQUANT, src=lay.acc_o.addr,
                    aux=lay.o_wscale.addr, dst=lay.y1.addr, count=cfg.hidden,
                    s_aux=quant.s_x, s_dst=quant.s_y1, misc=lay.x_in.addr,
                    tag="O projection + residual x into int8 y1 (addend lane)"))

    # 9. LayerNorm 2, FFN up, ReLU+requant, FFN down
    ops.append(ln_op("ln2", lay.ln2_p.addr, lay.y1.addr, lay.x2.addr, quant, cfg,
                     quant.s_y1, quant.s2))
    ops.append(MatMul(name="ffn_up", a=lay.x2, b=lay.w1, c=lay.acc_up,
                      n=cfg.ffn, k=cfg.hidden, tag="FFN up projection"))
    ops.append(_vpu("ffn_relu", isa.VpuMicro.REQUANT, src=lay.acc_up.addr,
                    aux=lay.up_wscale.addr, dst=lay.h8.addr, count=cfg.ffn,
                    s_dst=quant.s_h, misc=isa.MISC_REQUANT_RELU,
                    tag="ReLU + requant inside the macro (no host step)"))
    ops.append(MatMul(name="ffn_down", a=lay.h8, b=lay.w2, c=lay.acc_down,
                      n=cfg.hidden, k=cfg.ffn, tag="FFN down projection"))
    ops.append(_vpu("ffn_residual", isa.VpuMicro.REQUANT, src=lay.acc_down.addr,
                    aux=lay.down_wscale.addr, dst=lay.y2.addr, count=cfg.hidden,
                    s_aux=quant.s_y1, s_dst=quant.s_y2, misc=0xFFFF & lay.y1.addr,
                    tag="second residual (y1) into int8 y2 (addend lane)"))

    # 10. final LayerNorm, LM head, argmax
    ops.append(ln_op("lnf", lay.lnf_p.addr, lay.y2.addr, lay.x3.addr, quant, cfg,
                     quant.s_y2, quant.s3))
    ops.append(MatMul(name="logits", a=lay.x3, b=lay.wv, c=lay.acc_logits,
                      n=cfg.vocab, k=cfg.hidden, tag="LM head"))
    ops.append(_vpu("argmax", isa.VpuMicro.ARGMAX, src=lay.acc_logits.addr,
                    aux=lay.vocab_wscale.addr, dst=lay.next_token.addr,
                    count=cfg.vocab, elem=4,
                    tag="argmax of the dequantised logits, result is a u32"))

    header = isa.MirrorHeader(isa_level=isa.ISA_LEVEL_V03,
                              required_caps=isa.CAPS2_V03_IMAGE, page_id=position)
    config = cfg.to_json()
    config.update({
        "decode_token": tok, "kv_position": position,
        "prompt_tokens": [int(t) for t in tokens[:-1]],
        "attention_temperature": {
            "raw_units": 8192,
            "score_scale_product": quant.temperature_product,
            "target_scale_product": math.sqrt(d) / 8192.0,
            "k_scale_bf16": float(quant.k_scale[0]), "q_scale": quant.s_q,
        },
        "rope": {"theta_base": ROPE_THETA, "position": position,
                 "table_addr": f"0x{lay.rope_tab.addr:04x}"},
        "kv_views": [m.to_json() for m in metas],
        "slot_table": slots.to_json(),
        "host_steps": 0,
    })
    program = compiler.compile_ops(ops, memmap=lay.memmap, config=config,
                                   quant=quant.to_json(), name_prefix=f"p{position}_",
                                   header=header)
    program.header = isa.MirrorHeader(isa_level=isa.ISA_LEVEL_V03,
                                      required_caps=isa.CAPS2_V03_IMAGE,
                                      page_id=position, records=len(program.packets()))
    program.notes = [
        "v0.3 page: zero host steps -- embedding gather, 3 LayerNorms, 7 requants, "
        "2 RoPE passes, KV append, residual adds and argmax are all OP3 packets.",
        "OP3 is spec + reference-executor only: isa_v01_rtl treats it as E_OPCODE, so "
        "this page is rejected by a v0.2/v0.1 device (E_UNSUPPORTED_CAP) rather than "
        "half-executed.",
        "Outside the ISA remain only the image load (weights/embedding/tables/rope table) "
        "and the sampling of the argmax result by the next stage.",
    ]
    problems = compiler.validate_program(program)
    if problems:
        raise compiler.IsaError("program validation failed:\n  " + "\n  ".join(problems))
    return program


def _f32_table(values: Sequence[float]) -> bytes:
    return np.asarray(values, dtype="<f4").tobytes()


def load_image_v3(cfg: TinyConfig, model: GqaWeights, quant: QuantSpecV3,
                  lay: GqaLayoutV3, tokens: Sequence[int]) -> ref_exec.Memory:
    """The 64 KiB pre-state.  Everything here is boot DMA, not a decode step."""
    mem = ref_exec.Memory()
    w_qkv, _ = quantize_weights(model.w_qkv)
    w_o, _ = quantize_weights(model.w_o)
    w1, _ = quantize_weights(model.w1)
    w2, _ = quantize_weights(model.w2)
    wv, _ = quantize_weights(model.w_vocab)
    mem.load_bytes(lay.w_qkv.addr, np.ascontiguousarray(w_qkv.T).tobytes())
    mem.load_bytes(lay.w_o.addr, np.ascontiguousarray(w_o.T).tobytes())
    mem.load_bytes(lay.w1.addr, np.ascontiguousarray(w1.T).tobytes())
    mem.load_bytes(lay.w2.addr, np.ascontiguousarray(w2.T).tobytes())
    mem.load_bytes(lay.wv.addr, np.ascontiguousarray(wv.T).tobytes())
    mem.load_bytes(lay.embed.addr,
                   np.ascontiguousarray(quantize(model.embed.ravel(), quant.s_x)).tobytes())
    mem.load_bytes(lay.qkv_wscale.addr, _f32_table([quant.s1 * v for v in quant.w_qkv]))
    mem.load_bytes(lay.attn_wscale.addr, _f32_table(
        [float(quant.v_scale[h // cfg.q_per_kv]) for h in range(cfg.heads)
         for _ in range(cfg.head_dim)]))
    mem.load_bytes(lay.o_wscale.addr, _f32_table([quant.s_o * v for v in quant.w_o]))
    mem.load_bytes(lay.up_wscale.addr, _f32_table([quant.s2 * v for v in quant.w1]))
    mem.load_bytes(lay.down_wscale.addr, _f32_table([quant.s_h * v for v in quant.w2]))
    mem.load_bytes(lay.vocab_wscale.addr, _f32_table([quant.s3 * v for v in quant.w_vocab]))
    for buf, key, gamma, beta in (
            (lay.ln1_p, "ln1", model.ln1_g, model.ln1_b),
            (lay.ln2_p, "ln2", model.ln2_g, model.ln2_b),
            (lay.lnf_p, "lnf", model.lnf_g, model.lnf_b)):
        payload = (quantize(gamma, quant.ln_scales[f"{key}_gamma"]).tobytes()
                   + quantize(beta, quant.ln_scales[f"{key}_beta"]).tobytes())
        mem.load_bytes(buf.addr, payload)
    mem.load_bytes(lay.rope_tab.addr, rope_table(cfg).astype("<u4").tobytes())
    mem.load_bytes(lay.token_buf.addr,
                   np.asarray(list(tokens[:cfg.seq]), dtype="<u4").tobytes())
    # the OP35 slot entry is part of the dispatch table the host hands over
    mem.load_bytes(lay.slots.addr, b"".join(
        int(v).to_bytes(4, "little") for v in
        (int(tokens[-1]), lay.kv_cache.addr, len(tokens), 1, 0)) + b"\x00" * 12)
    return mem


@dataclass
class BuiltV3:
    cfg: TinyConfig
    model: GqaWeights
    quant: QuantSpecV3
    layout: GqaLayoutV3
    programs: list[compiler.Program]
    tokens: list[int]
    golden: dict

    @property
    def host_steps(self) -> int:
        return sum(1 for program in self.programs for step in program.steps
                   if step["kind"] == "host")

    def run(self, caps2: int = isa.CAPS2_MODEL,
            isa_level: int = isa.ISA_LEVEL_V03) -> tuple[ref_exec.Memory, list]:
        mem = load_image_v3(self.cfg, self.model, self.quant, self.layout, self.tokens)
        runs = [run_plan(program, mem, caps2=caps2, isa_level=isa_level)
                for program in self.programs]
        return mem, runs


def prepare_v3(name: str = "gqa2", seed: int = 20240101,
               tokens: Sequence[int] | None = None) -> BuiltV3:
    cfg = GQA_CONFIGS[name]
    tokens = list(tokens) if tokens is not None else default_tokens(seed)
    if len(tokens) > cfg.seq:
        raise ValueError(f"{len(tokens)} tokens, the configured sequence is {cfg.seq}")
    model = build_gqa_model(cfg, seed)
    quant = calibrate_v3(cfg, model, tokens)
    layout = plan_gqa_layout_v3(cfg)
    programs = [build_program_v3(cfg, model, quant, tokens, pos, layout)
                for pos in range(len(tokens))]
    golden = gqa_float_forward_v3(cfg, model, tokens)
    quant.clipped = clipping_v3(cfg, model, quant, tokens)
    return BuiltV3(cfg=cfg, model=model, quant=quant, layout=layout,
                   programs=programs, tokens=tokens, golden=golden)


def clipping_v3(cfg: TinyConfig, model: GqaWeights, quant: QuantSpecV3,
                tokens: Sequence[int]) -> dict:
    out = clipping_v2(cfg, model, quant, tokens)
    out["y1"] = float(np.mean(
        np.abs(gqa_float_forward_v3(cfg, model, tokens)["y1"]) > INT8_MAX * quant.s_y1))
    return out


def _read_i8_vec(mem: ref_exec.Memory, addr: int, n: int, scale: float) -> np.ndarray:
    return np.array([mem.read_i8(addr + i) * scale for i in range(n)])


def evaluate_v3(name: str = "gqa2", seed: int = 20240101,
                tokens: Sequence[int] | None = None) -> dict:
    """Compile + run the all-ISA layer (8 pages) and score it against float."""
    built = prepare_v3(name, seed, tokens)
    cfg, quant, lay, golden = built.cfg, built.quant, built.layout, built.golden
    mem, runs = built.run()
    bad = [r for r in runs if r.faulted]
    if bad:
        raise RuntimeError(f"{name}: page faulted ({isa.err_name(bad[0].error_code)}): "
                           f"{bad[0].message}")
    scales = quant.s3 * quant.w_vocab
    logits = np.array([mem.read_i32(lay.acc_logits.addr + 4 * i) * scales[i]
                       for i in range(cfg.vocab)])
    next_token = mem.read_u32(lay.next_token.addr)
    attn = _read_i8_vec(mem, lay.o8.addr, cfg.q_dim, quant.s_o)
    stages = {
        "x1": (lay.x1, quant.s1, "x1"),
        "y1": (lay.y1, quant.s_y1, "y1"),
        "x2": (lay.x2, quant.s2, "x2"),
        "ffn_hidden": (lay.h8, quant.s_h, "hidden"),
        "y2": (lay.y2, quant.s_y2, "y2"),
        "x3": (lay.x3, quant.s3, "x3"),
    }
    stage_errors = {}
    for key, (buf, scale, golden_key) in stages.items():
        values = _read_i8_vec(mem, buf.addr, len(golden[golden_key]), scale)
        stage_errors[key] = compare(np.asarray(golden[golden_key]), values)
    report = {
        "config": cfg.to_json(),
        "page_header": built.programs[-1].header.to_json(),
        "caps2_model": f"0x{isa.CAPS2_MODEL:08x}",
        "caps2_names": isa.caps2_names(isa.CAPS2_MODEL),
        "capability_check": {
            "v03_device": isa.err_name(isa.MirrorHeader(
                isa_level=isa.ISA_LEVEL_V03, required_caps=isa.CAPS2_V03_IMAGE).check()),
            "v02_device": isa.err_name(isa.MirrorHeader(
                isa_level=isa.ISA_LEVEL_V03,
                required_caps=isa.CAPS2_V03_IMAGE).check(caps2=isa.CAPS2_MODEL_V02)),
            "v01_device": isa.err_name(isa.MirrorHeader(
                isa_level=isa.ISA_LEVEL_V03,
                required_caps=isa.CAPS2_V03_IMAGE).check(caps2=0,
                                                         isa_level=isa.ISA_LEVEL_V01)),
        },
        "stats": _aggregate_stats(built.programs),
        "store": built.programs[-1].memmap.describe(),
        "quant": quant.to_json(),
        "temperature": {
            "score_scale_product": quant.temperature_product,
            "target_product": math.sqrt(cfg.head_dim) / 8192.0,
            "mismatch_factor": 8192 * quant.temperature_product / math.sqrt(cfg.head_dim),
        },
        "clipping": quant.clipped,
        "kv": {
            "kv_heads": cfg.kv_heads, "q_per_kv": cfg.q_per_kv,
            "head_dim": cfg.head_dim, "token_stride": cfg.token_stride,
            "cache_bytes": cfg.seq * cfg.token_stride,
            "k_scale": [float(v) for v in quant.k_scale],
            "v_scale": [float(v) for v in quant.v_scale],
        },
        "errors": {
            "logits_vs_golden": compare(golden["logits"], logits),
            "attn_vs_golden": compare(golden["attn"], attn),
            "stages_vs_golden": stage_errors,
        },
        "outputs": {
            "golden_top1": int(np.argmax(golden["logits"])),
            "hw_top1": int(np.argmax(logits)),
            "next_token_word": int(next_token),
            "golden_top5": [int(v) for v in np.argsort(-golden["logits"])[:5]],
            "hw_top5": [int(v) for v in np.argsort(-logits)[:5]],
            "golden_logits_head": [float(v) for v in golden["logits"][:4]],
            "hw_logits_head": [float(v) for v in logits[:4]],
        },
        "runtime": {
            "pages": len(runs),
            "host_steps": built.host_steps,
            "segments": sum(len(r.results) for r in runs),
            "cycles": sum(res.cycles for r in runs for res in r.results),
            "vpu_ops": sum(res.vpu_ops for r in runs for res in r.results),
            "bytes_written": sum(res.bytes_written for r in runs for res in r.results),
            "control_packets": sum(res.control_packets for r in runs for res in r.results),
        },
        "rollout": [
            {
                "position": i,
                "packets": len(program.packets()),
                "segments": len(program.segments),
                "host_steps": sum(1 for s in program.steps if s["kind"] == "host"),
                "est_cycles": program.stats()["est_cycles"],
                "vpu_packets": program.stats()["vpu_packets"],
            }
            for i, program in enumerate(built.programs)
        ],
        "tokens": [int(t) for t in built.tokens],
    }
    return {"built": built, "programs": built.programs, "layout": lay, "quant": quant,
            "model": built.model, "golden": golden, "report": report, "runs": runs}


def _aggregate_stats(programs: Sequence[compiler.Program]) -> dict:
    total = {"packets": 0, "gemm_packets": 0, "attn_packets": 0, "nop_packets": 0,
             "control_packets": 0, "vpu_packets": 0, "segments": 0,
             "max_packets_per_segment": 0, "est_cycles": 0, "packet_bytes": 0}
    for program in programs:
        stats = program.stats()
        for key in total:
            if key == "max_packets_per_segment":
                total[key] = max(total[key], stats[key])
            else:
                total[key] += stats[key]
    total["pages"] = len(programs)
    total["store_used_bytes"] = programs[-1].stats()["store_used_bytes"]
    return total

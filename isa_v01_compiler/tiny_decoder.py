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
    scale = float(node["scale"])
    q = np.clip(np.rint(values / scale), INT8_MIN, INT8_MAX).astype(np.int8)
    mem.load_bytes(int(node["addr"]), q.tobytes())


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
        return {"op": op, "n": n, "scale": float(step["dst"]["scale"])}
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
             snapshot_segments: Iterable[int] = ()) -> PlanRun:
    """Execute the ordered plan: host steps interleaved with ISA segments."""
    snapshots: dict[int, bytes] = {}
    want = set(snapshot_segments)
    results: list[ref_exec.SegmentResult] = []
    host_trace: list[dict] = []
    faulted = False
    for step in program.steps:
        if step["kind"] == "host":
            host_trace.append(apply_host_step(mem, step))
            continue
        index = int(step["segment"])
        seg = program.segments[index]
        if index in want:
            snapshots[index] = mem.snapshot()
        res = ref_exec.execute_segment(mem, seg.descriptors, seg.packets,
                                       attn_override=attn_override)
        results.append(res)
        if res.halted or res.blocked:
            faulted = True
            break
    return PlanRun(results=results, host_trace=host_trace, snapshots=snapshots, faulted=faulted)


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

"""本番のモデルの入力（本体の `RiichiEnv.ai_inputs`）を、numpy の表にして持ち、まとめてテンソルにする。

1つの判断の場面の入力は `Scene`。局・各者・捨て牌・副露・牌の種類・候補のトークンと、候補ごとのブロックの位置を
持つ。次元と名前の付いたまとまりは、本体の `ai_inputs_layout()` から読む（`LAYOUT`）。

`batch(scenes)` は、場面の並びを、詰め物をしたテンソルの辞書にする。捨て牌・副露・候補は数が変わるので、
いちばん多い場面に合わせて0で埋め、`*_mask`（本物の行が真）を付ける。`drop`（まとまりの名前の集合。
「種類.名前」）に挙げたまとまりは、その範囲を0にする（入力から外す）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from riichienv import _riichienv as core

LAYOUT: dict = core.ai_inputs_layout()
KINDS = ("round", "players", "discards", "melds", "kinds", "cand")
DIMS = {k: LAYOUT[k]["dim"] for k in KINDS}
BLOCK_DIM: int = LAYOUT["blocks"]

# 点数状況のまとまり（行動の網には渡さない）。
SITUATION_DROP = frozenset({"round.situation", "players.conditions", "cand.riichi_conditions"})

# 候補の行動の種類（本体の `CandKind`）。
DISCARD, RIICHI, ANKAN, KAKAN, KYUSHU, PASS, CHI, PON, DAIMINKAN, TSUMO, RON = range(11)
N_CAND_KINDS = 11
# 本体の候補の入力の「action」のまとまり：行動の種類 ＋ 切る牌34 ＋ 赤・ツモ切りの印2 ＋ 鳴いた牌34 ＋ 使った牌34
assert next(n for name, _, n in LAYOUT["cand"]["groups"] if name == "action") == N_CAND_KINDS + 104, (
    "候補の行動の種類の数が、本体（inputs.rs の CAND_KINDS）と合わない"
)


@dataclass
class Scene:
    """1つの判断の場面の入力（席から見たもの）。"""

    round: np.ndarray  # (ROUND,)
    players: np.ndarray  # (4, PLAYER)
    discards: np.ndarray  # (n, DISCARD)
    melds: np.ndarray  # (m, MELD)
    kinds: np.ndarray  # (34, KIND)
    cand: np.ndarray  # (c, CAND)
    blocks: np.ndarray  # (c, BLOCK) uint8
    cand_kinds: np.ndarray  # (c,) int
    # (c, 2) int8：候補ごとの、届く区分（一人麻雀の打点評価モデルだけが使う。solo.py の `reach_marks`）。なければ None
    reach: np.ndarray | None = None

    @classmethod
    def from_dict(cls, d: dict) -> Scene:
        f = lambda name, rows: np.frombuffer(d[name], dtype="<f4").reshape(rows, DIMS[name])  # noqa: E731
        n = d["n_cands"]
        return cls(
            round=np.frombuffer(d["round"], dtype="<f4").copy(),
            players=f("players", 4).copy(),
            discards=f("discards", d["n_discards"]).copy(),
            melds=f("melds", d["n_melds"]).copy(),
            kinds=f("kinds", 34).copy(),
            cand=f("cand", n).copy(),
            blocks=np.frombuffer(d["blocks"], dtype=np.uint8).reshape(n, BLOCK_DIM).copy(),
            cand_kinds=np.frombuffer(d["cand_kinds"], dtype=np.uint8).astype(np.int64),
        )

    @property
    def n_cands(self) -> int:
        return len(self.cand)


def group_slices(kind: str, names) -> list[slice]:
    """種類 `kind` のトークンのうち、名前 `names` のまとまりの範囲。"""
    return [slice(s, s + n) for name, s, n in LAYOUT[kind]["groups"] if name in names]


def drop_mask(drop) -> dict[str, np.ndarray]:
    """種類ごとの、残す次元の印（外すまとまりの範囲が0）。`drop` は「種類.名前」の集合。"""
    out = {}
    for kind in KINDS:
        m = np.ones(DIMS[kind], dtype=np.float32)
        names = {x.split(".", 1)[1] for x in drop if x.startswith(kind + ".")}
        for sl in group_slices(kind, names):
            m[sl] = 0.0
        out[kind] = m
    return out


# MPS は形ごとに計算グラフを作る（docs/ai_mps_memory_notes.md）。端末が MPS のとき、トークンの数と推論の束の
# 大きさを段に詰めて、形の種類を決まった数に抑える。刻みはどれも8の倍数（列の長さの種類を、和でつぶす）。
PAD_TOKEN_STEPS = {"discards": 16, "melds": 8, "cand": 16}
PAD_ROW_STEPS = (8, 16, 32, 64)  # 推論の束の段（超えたら 64 の倍数）
pad_shapes: bool | None = None  # None なら端末が MPS のときだけ詰める（テストで強制する）


def pads(device) -> bool:
    return torch.device(device).type == "mps" if pad_shapes is None else pad_shapes


def fill(items: list, device, full: int = 0) -> list:
    """端末が MPS のとき、並びを段の大きさ（`full` を渡したら `full`）まで、最後の要素の写しで埋める。"""
    if not pads(device) or not items:
        return items
    n = len(items)
    size = full or next((s for s in PAD_ROW_STEPS if n <= s), -(-n // PAD_ROW_STEPS[-1]) * PAD_ROW_STEPS[-1])
    return items + [items[-1]] * max(0, size - n)


def _pad(rows: list[np.ndarray], dim: int, dtype=np.float32, step: int = 0) -> tuple[np.ndarray, np.ndarray]:
    n = max([1, *(len(r) for r in rows)])
    n = -(-n // step) * step if step else n
    out = np.zeros((len(rows), n, dim), dtype=dtype)
    mask = np.zeros((len(rows), n), dtype=bool)
    for i, r in enumerate(rows):
        out[i, : len(r)] = r
        mask[i, : len(r)] = True
    return out, mask


def batch(scenes: list[Scene], device="cpu", drop=()) -> dict[str, torch.Tensor]:
    """場面の並びを、詰め物をしたテンソルの辞書にする。"""
    keep = drop_mask(drop)
    step = PAD_TOKEN_STEPS if pads(device) else {}
    t = lambda a: torch.from_numpy(a).to(device)  # noqa: E731
    d, dm = _pad([s.discards for s in scenes], DIMS["discards"], step=step.get("discards", 0))
    m, mm = _pad([s.melds for s in scenes], DIMS["melds"], step=step.get("melds", 0))
    c, cm = _pad([s.cand for s in scenes], DIMS["cand"], step=step.get("cand", 0))
    b, _ = _pad([s.blocks for s in scenes], BLOCK_DIM, np.uint8, step.get("cand", 0))
    return {
        "round": t(np.stack([s.round for s in scenes]) * keep["round"]),
        "players": t(np.stack([s.players for s in scenes]) * keep["players"]),
        "discards": t(d * keep["discards"]),
        "discards_mask": t(dm),
        "melds": t(m * keep["melds"]),
        "melds_mask": t(mm),
        "kinds": t(np.stack([s.kinds for s in scenes]) * keep["kinds"]),
        "cand": t(c * keep["cand"]),
        "cand_mask": t(cm),
        "blocks": t(b.astype(np.float32) / 4.0),
    }


def scene_of(env, obs, draw_max_shanten: int | None = None) -> tuple[Scene, dict]:
    """対局 `env` の観測 `obs` の場面と、候補の行動（`cand_first`・`cand_second`）を持つ辞書。"""
    d = env.ai_inputs(obs, draw_max_shanten)
    return Scene.from_dict(d), {"first": d["cand_first"], "second": d["cand_second"], "kinds": d["cand_kinds"]}


def without(x: dict[str, torch.Tensor], drop) -> dict[str, torch.Tensor]:
    """テンソルの辞書 `x` の、まとまり `drop`（「種類.名前」の集合）の範囲を0にした写し。"""
    out = dict(x)
    for kind in KINDS:
        names = {d.split(".", 1)[1] for d in drop if d.startswith(kind + ".")}
        sls = group_slices(kind, names)
        if sls:
            v = out[kind].clone()
            for sl in sls:
                v[..., sl] = 0.0
            out[kind] = v
    return out

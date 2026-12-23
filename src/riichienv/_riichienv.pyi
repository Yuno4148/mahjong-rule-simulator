from __future__ import annotations

import os
from enum import IntEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from riichienv.visualizer import GameViewer

class KanDora(IntEnum):
    Disabled = 0
    Immediate = 1
    Delayed = 2

class RiichiWithoutDraw(IntEnum):
    Forbidden = 0
    ExceptHoutei = 1
    Allowed = 2

class MultipleRon(IntEnum):
    Atamahane = 0
    DoubleRon = 1
    TripleRon = 2

class Renhou(IntEnum):
    """Renhou value; always added to the other yaku."""

    Disabled = 0
    Mangan = 1  # 4-han yaku
    Baiman = 2  # 8-han yaku
    Yakuman = 3

class WallKind(IntEnum):
    Current = 0
    Zan = 1

class PullTile(IntEnum):
    North = 0
    Flower = 1

class PullReplacement(IntEnum):
    Rinshan = 0
    StandIn = 1

class PullTiming(IntEnum):
    Current = 0
    AfterDraw = 1

class RedFives(IntEnum):
    OnePerSuit = 0
    All = 1

class KanDoraTiming(IntEnum):
    Current = 0
    Immediate = 1

class KanLimit(IntEnum):
    Current = 0
    LastTwoDrawable = 1

class Scoring(IntEnum):
    FuTsumoLoss = 0
    Table = 1

class YakuTable(IntEnum):
    Current = 0
    Zan = 1

class ThirteenHan(IntEnum):
    Current = 0
    YakumanPoints = 1

class RiichiWhen(IntEnum):
    ThreeDrawable = 0
    NotHaiteiDrawer = 1

class DoubleRonRenchan(IntEnum):
    AnyDealer = 0
    HeadWinner = 1

class TenpaiShape(IntEnum):
    Current = 0
    ExcludeSelfUsed = 1

class Nagashi(IntEnum):
    Mangan = 0
    Yakuman = 1

class Bust(IntEnum):
    BelowZero = 0
    ZeroOrBelow = 1

class AllLastDealer(IntEnum):
    Current = 0
    Choose = 1

class IllegalAction(IntEnum):
    Chombo = 0
    Error = 1

class Results(IntEnum):
    RankPoints = 0
    Chips = 1

class SanmaRule:
    """Three-player rule settings. See docs/sanma_zan_design.md section 3."""

    kuikae_forbidden: bool
    allows_ron_on_ankan_for_kokushi_musou: bool
    is_kokushi_musou_13machi_double: bool
    is_suuankou_tanki_double: bool
    is_junsei_chuurenpoutou_double: bool
    is_daisuushii_double: bool
    yakuman_pao_is_liability_only: bool
    dealer_first_discard_is_tedashi: bool
    wall: WallKind
    pull_tile: PullTile
    ron_on_pull: bool
    pull_replacement: PullReplacement
    pull_ends_first_turn: bool
    pull_clears_ippatsu: bool
    pull_timing: PullTiming
    north_is_yakuhai: bool
    red_fives: RedFives
    shiro_pocchi: bool
    kan_dora_timing: KanDoraTiming
    kan_limit: KanLimit
    scoring: Scoring
    points_table: list[list[int]]
    honba_ron: int
    honba_tsumo_each: int
    starting_score: int
    noten_pool: int
    yaku_table: YakuTable
    chiitoi_four_of_a_kind: bool
    thirteen_han: ThirteenHan
    yakuman_stacking: bool
    pao: bool
    riichi_skip_win: bool
    open_riichi: bool
    riichi_when: RiichiWhen
    double_ron_renchan: DoubleRonRenchan
    abortive_draws: bool
    tenpai_shape: TenpaiShape
    nagashi: Nagashi
    nagashi_dealer_renchan: bool | None
    nagashi_honba_increases: bool | None
    nagashi_takes_sticks: bool | None
    nagashi_tenpai_payments: bool | None
    nagashi_adds_honba: bool | None
    bust: Bust
    west_round: bool
    all_last_dealer: AllLastDealer
    leftover_sticks_to_top: bool
    illegal_action: IllegalAction
    results: Results
    chip_end_second: list[int | None]
    chip_end_third: list[int | None]
    chip_ippatsu: int
    chip_ura: int
    chip_pocchi: int
    chip_yakuman_ron: int
    chip_yakuman_tsumo_each: int
    chip_bust: int
    chip_four_flowers_ron: int
    chip_four_flowers_tsumo_each: int

    def __init__(self, preset: str | None = None, **kwargs: Any) -> None:
        """``from_game_rule(GameRule())`` (or the named preset) with the given fields overridden.
        Enum fields also accept names."""
        ...
    @staticmethod
    def preset(name: str) -> SanmaRule: ...
    @staticmethod
    def preset_names() -> list[str]: ...
    @staticmethod
    def from_game_rule(rule: GameRule) -> SanmaRule: ...
    def validate(self) -> None: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(text: str) -> SanmaRule: ...

class GameRule:
    """Rule configuration. See docs/design.md for the 30 items."""

    starting_score: int
    return_score: int
    uma: list[int]
    floating_uma: list[list[int]] | None
    aka_dora: bool
    ippatsu: bool
    nagashi_mangan: bool
    renhou: Renhou
    ura_dora: bool
    kan_dora: KanDora
    riichi_without_draw: RiichiWithoutDraw
    riichi_ankan: bool
    riichi_ankan_drawn_tile_only: bool
    riichi_ankan_keep_mentsu: bool
    riichi_ankan_keep_waits: bool
    riichi_ankan_keep_yaku: bool
    riichi_skip_win: bool
    kuitan: bool
    atozuke: bool
    doujun_furiten: bool
    kuikae_forbidden: bool
    multiple_ron: MultipleRon
    kyuushu_kyuuhai: bool
    suufon_renda: bool
    suukan_sanra: bool
    suucha_riichi: bool
    kiriage_mangan: bool
    double_wind_pair_fu: int
    rinshan_tsumo_fu: bool
    kazoe_yakuman: bool
    yakuman_limit: int
    is_kokushi_musou_13machi_double: bool
    is_suuankou_tanki_double: bool
    is_junsei_chuurenpoutou_double: bool
    is_daisuushii_double: bool
    pao_daisangen: bool
    pao_daisuushii: bool
    pao_suukantsu: bool
    yakuman_pao_is_liability_only: bool
    allows_ron_on_ankan_for_kokushi_musou: bool
    noten_penalty: int
    formal_tenpai: bool
    renchan_on_abortive_draw: bool
    honba_points: int
    agari_yame: bool
    tobi: bool
    nishi_iri: bool
    leftover_deposit_to_top: bool
    uma_tie_split: bool
    dealer_first_discard_is_tedashi: bool
    def __init__(self, **kwargs: Any) -> None:
        """Start from the Tenhou values and override the given fields."""
    @staticmethod
    def default_tenhou() -> GameRule: ...
    @staticmethod
    def default_mjsoul() -> GameRule: ...
    @staticmethod
    def default_renmei() -> GameRule: ...
    @staticmethod
    def default_saikouisen() -> GameRule: ...
    @staticmethod
    def default_kyoukai() -> GameRule: ...
    @staticmethod
    def default_wrc() -> GameRule: ...
    @staticmethod
    def preset(name: str) -> GameRule: ...
    @staticmethod
    def preset_names() -> list[str]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(text: str) -> GameRule: ...
    def save(self, path: str | os.PathLike[str]) -> None: ...
    @staticmethod
    def load(path: str | os.PathLike[str]) -> GameRule: ...

class Wind:
    East: Wind
    South: Wind
    West: Wind
    North: Wind
    def __int__(self) -> int: ...

class MeldType:
    Chi: MeldType
    Pon: MeldType
    Daiminkan: MeldType
    Ankan: MeldType
    Kakan: MeldType
    def __int__(self) -> int: ...

class Phase(IntEnum):
    WaitAct = 0
    WaitResponse = 1

class ActionType:
    DISCARD: ActionType
    CHI: ActionType
    PON: ActionType
    DAIMINKAN: ActionType
    RON: ActionType
    RIICHI: ActionType
    TSUMO: ActionType
    PASS: ActionType
    ANKAN: ActionType
    KAKAN: ActionType
    KYUSHU_KYUHAI: ActionType
    KITA: ActionType
    OPEN_RIICHI: ActionType
    CONTINUE_GAME: ActionType
    END_GAME: ActionType
    POCCHI_WIN: ActionType
    # PascalCase aliases (deprecated)
    Discard: ActionType
    Chi: ActionType
    Pon: ActionType
    Daiminkan: ActionType
    Ron: ActionType
    Riichi: ActionType
    Tsumo: ActionType
    Pass: ActionType
    Ankan: ActionType
    Kakan: ActionType
    KyushuKyuhai: ActionType
    Kita: ActionType
    def __int__(self) -> int: ...

class Action:
    action_type: ActionType
    tile: int
    consume_tiles: list[int]

    def __init__(self, action_type: ActionType, tile: int = 0, consume_tiles: list[int] = []): ...
    def to_dict(self) -> dict[str, Any]: ...
    def to_mjai(self, red_fives: bool) -> str:
        """MJAI message. red_fives: whether the game uses red fives (env.rule.aka_dora)."""

class Action3P:
    action_type: ActionType
    tile: int | None
    consume_tiles: list[int]
    actor: int | None

    def __init__(
        self,
        type: ActionType = ActionType.PASS,  # noqa: A002
        tile: int | None = None,
        consume_tiles: list[int] = [],
        actor: int | None = None,
    ): ...
    def to_dict(self) -> dict[str, Any]: ...
    def to_mjai(self) -> str: ...
    def encode(self) -> int: ...

class Meld:
    meld_type: MeldType
    tiles: list[int]
    opened: bool
    from_who: int
    def __init__(self, meld_type: MeldType, tiles: list[int], opened: bool, from_who: int = -1): ...

class Conditions:
    tsumo: bool
    riichi: bool
    double_riichi: bool
    ippatsu: bool
    haitei: bool
    houtei: bool
    rinshan: bool
    chankan: bool
    tsumo_first_turn: bool
    player_wind: Wind
    round_wind: Wind
    riichi_sticks: int
    honba: int
    kita_count: int
    is_sanma: bool
    num_players: int
    renhou: bool
    def __init__(
        self,
        tsumo: bool = False,
        riichi: bool = False,
        double_riichi: bool = False,
        ippatsu: bool = False,
        haitei: bool = False,
        houtei: bool = False,
        rinshan: bool = False,
        chankan: bool = False,
        tsumo_first_turn: bool = False,
        player_wind: Wind | int = 0,
        round_wind: Wind | int = 0,
        riichi_sticks: int = 0,
        honba: int = 0,
        kita_count: int = 0,
        is_sanma: bool = False,
        num_players: int = 4,
        renhou: bool = False,
    ): ...

class Yaku:
    id: int
    name: str
    name_en: str
    tenhou_id: int
    mjsoul_id: int
    def __repr__(self) -> str: ...

class WinResult:
    is_win: bool
    yakuman: bool
    ron_agari: int
    tsumo_agari_oya: int
    tsumo_agari_ko: int
    yaku: list[int]
    yaku_han: list[int]
    han: int
    fu: int
    pao_payer: int | None
    has_win_shape: bool
    def yaku_list(self) -> list[Yaku]: ...

class WinResultContext:
    actual: WinResult
    agari_tile: int
    conditions: Conditions
    dora_indicators: list[int]
    expected_fu: int
    expected_han: int
    expected_yaku: list[int]
    melds: list[Meld]
    seat: int
    tiles: list[int]
    ura_indicators: list[int]
    def calculate(self, calculator: HandEvaluator, conditions: Conditions | None = None) -> WinResult: ...
    def create_calculator(self) -> HandEvaluator: ...

class WinResultContextIterator:
    def __next__(self) -> WinResultContext: ...
    def __iter__(self) -> WinResultContextIterator: ...

class HandEvaluator:
    def __init__(self, tiles: list[int], melds: list[Meld] = []): ...
    def calc(
        self,
        win_tile: int,
        dora_indicators: list[int],
        ura_indicators: list[int],
        conditions: Conditions,
        rule: GameRule | None = None,
    ) -> WinResult: ...
    def is_tenpai(self) -> bool: ...
    def get_waits(self) -> list[int]: ...
    @staticmethod
    def hand_from_text(text: str) -> HandEvaluator: ...

class HandEvaluator3P:
    def __init__(self, tiles: list[int], melds: list[Meld] = []): ...
    def calc(
        self,
        win_tile: int,
        dora_indicators: list[int] = [],
        ura_indicators: list[int] = [],
        conditions: Conditions | None = None,
    ) -> WinResult: ...
    def is_tenpai(self) -> bool: ...
    def get_waits(self) -> list[int]: ...
    def get_waits_u8(self) -> list[int]: ...
    @staticmethod
    def hand_from_text(text: str) -> HandEvaluator3P: ...

class Observation:
    """A 4-player (yonma) game observation for a single player.

    Contains the player's hand, visible game events, and the set of
    legal actions available at the current decision point.  Returned by
    :meth:`RiichiEnv.step`, :meth:`RiichiEnv.reset`, and related methods.

    Attributes:
        player_id: Seat index of the observing player (0-3).
        hand: Tile ids currently in the player's hand.
        events: Accumulated MJAI JSON event strings visible to this player.
        prev_events_size: Number of events already consumed; used internally
            by :meth:`new_events` to return only unseen events.
    """

    events: list[Any]
    hand: list[int]
    player_id: int
    prev_events_size: int
    forced_tedashi: bool
    red_fives: bool
    """Whether the game uses red fives (GameRule.aka_dora)."""
    def new_events(self) -> list[str]:
        """Return MJAI JSON events unseen by this player since their previous observation.

        Each call returns only the events accumulated since the last observation
        for this player.  On the first observation of a hand this may include
        ``start_game``, ``start_kyoku``, and earlier events from the hand.

        Returns:
            A list of MJAI JSON strings, one per event.

        Example::

            obs = observations[player_id]
            for ev_json in obs.new_events():
                ev = json.loads(ev_json)
                print(ev["type"])   # e.g. "tsumo", "dahai", "pon", ...
        """
        ...
    def legal_actions(self) -> list[Action]:
        """Return the list of legal actions available to the player.

        The returned actions represent every valid move the player can make
        at the current decision point (e.g. discard a tile, declare riichi,
        call pon/chi/kan, tsumo, ron, or pass).

        Returns:
            A list of :class:`Action` objects.  An empty list means the
            player has no decision to make at this point.

        Example::

            obs = observations[player_id]
            actions = obs.legal_actions()
            # Pick a random legal action
            import random
            chosen = random.choice(actions)
            observations = env.step({player_id: chosen})
        """
        ...
    def select_action_from_mjai(self, mjai: str | dict[str, Any]) -> Action | None:
        """Find the legal action matching an MJAI event, or ``None`` if no match."""
        ...
    def to_dict(self) -> dict[str, Any]:
        """Convert this observation to a plain dictionary."""
        ...
    def serialize_to_base64(self) -> str:
        """Serialize to a base64-encoded JSON string."""
        ...
    @staticmethod
    def deserialize_from_base64(s: str) -> Observation:
        """Deserialize from a base64-encoded JSON string."""
        ...
    def encode(self) -> bytes:
        """Encode the observation into a compact binary feature representation.

        Produces a ``(74, 34)`` float32 feature tensor serialized as raw bytes.
        The 74 channels include hand tile counts, melds, dora indicators,
        discard history, riichi status, wind, scores, waits, and more.

        Returns:
            Raw bytes of length ``74 * 34 * 4`` (float32).

        Example::

            import numpy as np

            obs = observations[player_id]
            buf = obs.encode()
            features = np.frombuffer(buf, dtype=np.float32).reshape(74, 34)
        """
        ...
    def encode_discard_history_decay(self, decay_rate: float | None = None) -> bytes:
        """Encode discard history with exponential decay.

        Shape: ``(4, 34)`` / dtype: ``float32``.

        Each of the 4 players has a 34-tile plane where earlier discards
        are exponentially decayed toward zero.
        """
        ...
    def encode_yaku_possibility(self) -> bytes:
        """Encode yaku possibility features for each player.

        Shape: ``(4, 21, 2)`` / dtype: ``float32``.

        For each of the 4 players, 21 yaku types × 2 (tsumo / ron).
        """
        ...
    def encode_furiten_ron_possibility(self) -> bytes:
        """Encode furiten / ron possibility features.

        Shape: ``(4, 21)`` / dtype: ``float32``.

        For each of the 4 players, ron-possibility flags based on
        tsumogiri patterns across 21 yaku types.
        """
        ...
    def encode_shanten_efficiency(self) -> bytes:
        """Encode shanten and tile efficiency features.

        Shape: ``(4, 4)`` / dtype: ``float32``.

        For each of the 4 players: ``[shanten, effective_tiles,
        best_ukeire, turn_count]``.
        """
        ...
    def encode_kawa_overview(self) -> bytes:
        """Encode river (kawa) overview features for all players.

        Shape: ``(4, 7, 34)`` / dtype: ``float32``.

        For each of the 4 players, 7 channels
        (count1–count4, aka5m, aka5p, aka5s) × 34 tile types.
        """
        ...
    def encode_fuuro_overview(self) -> bytes:
        """Encode open-meld (fuuro) overview features for all players.

        Shape: ``(4, 4, 5, 34)`` / dtype: ``float32``.

        For each of the 4 players, up to 4 melds × 5 channels
        (tile1–tile4, aka) × 34 tile types.
        """
        ...
    def encode_ankan_overview(self) -> bytes:
        """Encode closed-kan (ankan) overview features for all players.

        Shape: ``(4, 34)`` / dtype: ``float32``.

        Binary flags indicating which tile types each player has
        declared as closed kan.
        """
        ...
    def encode_action_availability(self) -> bytes:
        """Encode which action types are currently available.

        Shape: ``(11,)`` / dtype: ``float32``.

        Flags for: ``[riichi, chi_low, chi_mid, chi_high, pon,
        daiminkan, ankan, kakan, agari, kyuushukyuuhai, pass]``.
        """
        ...
    def encode_riichi_sutehais(self) -> bytes:
        """Encode the riichi declaration discard tiles for all players.

        Shape: ``(3, 3)`` / dtype: ``float32``.

        For each of the 3 opponents: ``[tile_type, is_aka, is_dora]``.
        """
        ...
    def encode_last_tedashis(self) -> bytes:
        """Encode the last hand-picked discard for all players.

        Shape: ``(3, 3)`` / dtype: ``float32``.

        For each of the 3 opponents: ``[tile_type, is_aka, is_dora]``.
        """
        ...
    def encode_pass_context(self) -> bytes:
        """Encode contextual features relevant to the pass action.

        Shape: ``(3,)`` / dtype: ``float32``.

        Context about the currently offered tile:
        ``[tile_type, is_aka, is_dora]``.
        """
        ...
    def encode_discard_candidates(self) -> bytes:
        """Encode candidate tiles for discard selection.

        Shape: ``(5,)`` / dtype: ``float32``.

        ``[hand_size, keep_shanten_ratio, increase_shanten_ratio,
        is_tenpai, riichi_declared]``.
        """
        ...
    def encode_extended(self) -> bytes:
        """Encode extended features (combination of multiple feature planes).

        Shape: ``(215, 34)`` / dtype: ``float32``.

        Concatenation of base (74) + discard_decay (4) + shanten (16) +
        ankan (4) + fuuro (80) + action_avail (11) + discard_cand (5) +
        pass_ctx (3) + last_tedashis (9) + riichi_sutehais (9) = 215
        channels, each with 34 tile-type columns.

        Example::

            import numpy as np

            buf = obs.encode_extended()
            features = np.frombuffer(buf, dtype=np.float32).reshape(215, 34)
        """
        ...
    def encode_seq_sparse(self, game_style: int = 1) -> bytes:
        """Encode sequence features as sparse token ids.

        Shape: variable-length 1-D array (up to 25 elements) / dtype: ``uint16``.
        """
        ...
    def encode_seq_numeric(self) -> bytes:
        """Encode sequence features as numeric values.

        Shape: ``(12,)`` / dtype: ``float32``.
        """
        ...
    def encode_seq_progression(self) -> bytes:
        """Encode sequence progression features.

        Shape: ``(N, 5)`` / dtype: ``uint16``.

        Each row represents one action-history step with 5 token values.
        """
        ...
    def encode_seq_candidates(self) -> bytes:
        """Encode sequence candidate features.

        Shape: ``(M, 4)`` / dtype: ``uint16``.

        Each row represents one legal action candidate with 4 token values.
        """
        ...
    def __init__(self, *args: Any, **kwargs: Any): ...

class Observation3P:
    """A 3-player (sanma) game observation for a single player.

    Similar to :class:`Observation` but tailored for 3-player mahjong.
    Arrays indexed by player use length-3 lists ordered as
    ``[self, shimocha, kamicha]`` (relative seat order).

    Attributes:
        player_id: Seat index of the observing player (0-2).
        hands: Tile ids for each player's hand (own hand is fully visible;
            others are empty unless revealed).
        melds: Open / closed melds for each player.
        discards: Discarded tile ids for each player.
        dora_indicators: Currently visible dora indicator tiles.
        scores: Point totals for each player.
        riichi_declared: Whether each player has declared riichi.
        honba: Current honba (repeat) counter.
        riichi_sticks: Number of riichi sticks on the table.
        round_wind: Round wind (0=East, 1=South, 2=West).
        oya: Seat index of the dealer.
        kyoku_index: Current kyoku (hand) number within the round.
        waits: Winning tile ids if the player is tenpai.
        is_tenpai: Whether the player is currently tenpai.
        tsumogiri_flags: Per-player flags indicating tsumogiri for each discard.
        riichi_sutehais: The tile discarded for riichi declaration per player,
            or ``None`` if not yet declared.
        last_tedashis: The last tedashi (hand-picked discard) per player,
            or ``None``.
        last_discard: The most recently discarded tile id, or ``None``.
    """

    player_id: int
    hands: list[list[int]]
    melds: list[list[Meld]]
    discards: list[list[int]]
    dora_indicators: list[int]
    scores: list[int]
    riichi_declared: list[bool]
    honba: int
    riichi_sticks: int
    round_wind: int
    oya: int
    kyoku_index: int
    waits: list[int]
    is_tenpai: bool
    tsumogiri_flags: list[list[bool]]
    forced_tedashi: bool
    riichi_sutehais: list[int | None]
    last_tedashis: list[int | None]
    last_discard: int | None
    zan: bool
    """ザンルールの進行の観測か（行動の番号の表は 90 個）。"""
    chips: list[int]
    flowers: list[list[int]]
    open_hands: list[list[int]]
    zan_stage: str
    start_oya: int
    wall_remaining: int
    kan_count: int
    replacement_left: int
    ippatsu: list[bool]
    double_riichi: list[bool]
    river_zan: list[list[int]]
    genbutsu: list[list[bool]]
    chips_bonus: list[int]
    chips_tobi: list[int]
    chips_settle: list[int]
    ura_shown: list[int]
    renchan: bool
    @property
    def hand(self) -> list[int]:
        """Shorthand for ``hands[player_id]``."""
        ...
    def events(self) -> list[Any]:
        """Return accumulated MJAI JSON events visible to this player."""
        ...
    def legal_actions(self) -> list[Action3P]:
        """Return the list of legal actions available to the player.

        The returned actions represent every valid move the player can make
        at the current decision point (e.g. discard a tile, declare riichi,
        call pon/kan, tsumo, ron, kita, or pass).

        Returns:
            A list of :class:`Action3P` objects.  An empty list means the
            player has no decision to make at this point.

        Example::

            obs = observations[player_id]
            actions = obs.legal_actions()
            # Pick a random legal action
            import random
            chosen = random.choice(actions)
            observations = env.step({player_id: chosen})
        """
        ...
    def mask(self) -> bytes:
        """Return a boolean action mask as raw bytes."""
        ...
    def action_space_size(self) -> int:
        """Return the total action space size for 3-player mahjong."""
        ...
    def find_action(self, action_id: int) -> Action3P | None:
        """Find the legal action whose encoded id equals *action_id*, or ``None``."""
        ...
    def select_action_from_mjai(self, mjai_data: str | dict[str, Any]) -> Action3P | None:
        """Find the legal action matching an MJAI event, or ``None`` if no match."""
        ...
    def new_events(self) -> list[str]:
        """Return MJAI JSON events unseen by this player since their previous observation.

        Each call returns only the events accumulated since the last observation
        for this player.  On the first observation of a hand this may include
        ``start_game``, ``start_kyoku``, and earlier events from the hand.

        Returns:
            A list of MJAI JSON strings, one per event.

        Example::

            obs = observations[player_id]
            for ev_json in obs.new_events():
                ev = json.loads(ev_json)
                print(ev["type"])   # e.g. "tsumo", "dahai", "pon", ...
        """
        ...
    def to_dict(self) -> dict[str, Any]:
        """Convert this observation to a plain dictionary."""
        ...
    def serialize_to_base64(self) -> str:
        """Serialize to a base64-encoded JSON string."""
        ...
    @staticmethod
    def deserialize_from_base64(s: str) -> Observation3P:
        """Deserialize from a base64-encoded JSON string."""
        ...
    def encode_discard_history_decay(self, decay_rate: float | None = None) -> bytes:
        """Encode discard history with exponential decay.

        Shape: ``(3, 27)`` / dtype: ``float32``.

        Each of the 3 players has a 27-tile plane where earlier discards
        are exponentially decayed toward zero.
        """
        ...
    def encode_furiten_ron_possibility(self) -> bytes:
        """Encode furiten / ron possibility features.

        Shape: ``(3, 21)`` / dtype: ``float32``.

        For each of the 3 players, ron-possibility flags based on
        tsumogiri patterns across 21 yaku types.
        """
        ...
    def encode_yaku_possibility(self) -> bytes:
        """Encode yaku possibility features for each player.

        Shape: ``(3, 21, 2)`` / dtype: ``float32``.

        For each of the 3 players, 21 yaku types × 2 (tsumo / ron).
        """
        ...
    def encode(self) -> bytes:
        """Encode the observation into a compact binary feature representation.

        Shape: ``(74, 27)`` / dtype: ``float32``.

        Produces a ``(74, 27)`` float32 feature tensor serialized as raw
        bytes.  The 74 channels include hand tile counts, melds, dora
        indicators, discard history, riichi status, wind, scores, waits,
        and more.  The tile dimension uses the 27-tile compact encoding
        for 3-player mahjong.

        Returns:
            Raw bytes of length ``74 * 27 * 4`` (float32).

        Example::

            import numpy as np

            obs = observations[player_id]
            buf = obs.encode()
            features = np.frombuffer(buf, dtype=np.float32).reshape(74, 27)
        """
        ...
    def encode_shanten_efficiency(self) -> bytes:
        """Encode shanten and tile efficiency features.

        Shape: ``(3, 4)`` / dtype: ``float32``.

        For each of the 3 players: ``[shanten, effective_tiles,
        best_ukeire, turn_count]``.  ``effective_tiles`` is normalized
        by 27 (compact tile count).
        """
        ...
    def encode_kawa_overview(self) -> bytes:
        """Encode river (kawa) overview features for all players.

        Shape: ``(3, 7, 27)`` / dtype: ``float32``.

        For each of the 3 players, 7 channels
        (count1–count4, aka5m, aka5p, aka5s) × 27 compact tile types.
        """
        ...
    def encode_fuuro_overview(self) -> bytes:
        """Encode open-meld (fuuro) overview features for all players.

        Shape: ``(3, 4, 5, 27)`` / dtype: ``float32``.

        For each of the 3 players, up to 4 melds × 5 channels
        (tile1–tile4, aka) × 27 compact tile types.
        """
        ...
    def encode_ankan_overview(self) -> bytes:
        """Encode closed-kan (ankan) overview features for all players.

        Shape: ``(3, 27)`` / dtype: ``float32``.

        Binary flags indicating which tile types each player has
        declared as closed kan.
        """
        ...
    def encode_action_availability(self) -> bytes:
        """Encode which action types are currently available.

        Shape: ``(11,)`` / dtype: ``float32``.

        Flags for: ``[riichi, chi_low, chi_mid, chi_high, pon,
        daiminkan, ankan, kakan, agari, kyuushukyuuhai, pass]``.
        """
        ...
    def encode_riichi_sutehais(self) -> bytes:
        """Encode the riichi declaration discard tiles for all players.

        Shape: ``(2, 3)`` / dtype: ``float32``.

        For each of the 2 opponents: ``[tile_type, is_aka, is_dora]``.
        """
        ...
    def encode_last_tedashis(self) -> bytes:
        """Encode the last hand-picked discard for all players.

        Shape: ``(2, 3)`` / dtype: ``float32``.

        For each of the 2 opponents: ``[tile_type, is_aka, is_dora]``.
        """
        ...
    def encode_pass_context(self) -> bytes:
        """Encode contextual features relevant to the pass action.

        Shape: ``(3,)`` / dtype: ``float32``.

        Context about the currently offered tile:
        ``[tile_type, is_aka, is_dora]``.
        """
        ...
    def encode_discard_candidates(self) -> bytes:
        """Encode candidate tiles for discard selection.

        Shape: ``(5,)`` / dtype: ``float32``.

        ``[hand_size, keep_shanten_ratio, increase_shanten_ratio,
        is_tenpai, riichi_declared]``.
        """
        ...
    def encode_extended(self) -> bytes:
        """Encode extended features (combination of multiple feature planes).

        Shape: ``(215, 27)`` / dtype: ``float32``.

        Concatenation of base (74) + discard_decay (4) + shanten (16) +
        ankan (4) + fuuro (80) + action_avail (11) + discard_cand (5) +
        pass_ctx (3) + last_tedashis (9) + riichi_sutehais (9) = 215
        channels, each with 27 compact tile-type columns.  Channels that
        correspond to the absent 4th player are zero-padded.

        Example::

            import numpy as np

            buf = obs.encode_extended()
            features = np.frombuffer(buf, dtype=np.float32).reshape(215, 27)
        """
        ...
    def __init__(self, *args: Any, **kwargs: Any): ...

class Kyoku:
    events: list[dict]
    rule: GameRule
    def grp_features(self) -> dict[str, Any]: ...
    def take_win_result_contexts(self) -> WinResultContextIterator: ...
    def take_grp_features(self) -> dict[str, Any]: ...
    def steps(
        self, seat: int | None = None, rule: GameRule | None = None, skip_single_action: bool | None = None
    ) -> KyokuStepIterator: ...
    def __iter__(self) -> KyokuIterator: ...

class KyokuIterator:
    def __next__(self) -> Any: ...
    def __iter__(self) -> KyokuIterator: ...

class KyokuStepIterator:
    def __next__(self) -> Any: ...
    def __iter__(self) -> KyokuStepIterator: ...

class MjSoulReplay:
    num_rounds: int
    @staticmethod
    def from_json(json_str: str) -> MjSoulReplay: ...
    @staticmethod
    def from_dict(paifu: dict) -> MjSoulReplay: ...
    def take_kyokus(self) -> list[Kyoku]: ...
    def verify(self) -> None: ...
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...

class MjaiReplay:
    def __init__(self) -> None: ...
    @staticmethod
    def from_jsonl(path: str, rule: str | None = None) -> MjaiReplay: ...
    def num_rounds(self) -> int: ...
    def take_kyokus(self) -> KyokuIterator: ...

class RiichiEnv:
    # ZAN games (SanmaRule): assigning oya, riichi_sticks, honba or round_wind, and set_scores() /
    # set_state(), raise ValueError (pass the start of a half-game to reset instead).
    oya: int
    riichi_sticks: int
    honba: int
    current_player: int
    phase: Phase
    needs_tsumo: bool
    drawn_tile: int | None
    hands: list[list[int]]
    riichi_declared: list[bool]
    wall: list[int]
    discards: list[list[int]]
    mjai_log: list[dict[str, Any]]
    _custom_honba: int
    _custom_round_wind: int

    active_players: list[int]
    agari_results: list[Any]
    current_claims: dict[int, Any]
    dora_indicators: list[int]
    double_riichi_declared: list[bool]
    forbidden_discards: list[list[int]]
    game_type: Any
    ippatsu_cycle: list[bool]
    is_done: bool
    is_first_turn: bool
    is_rinshan_flag: bool
    kyoku_idx: int
    last_agari_results: Any
    last_discard: tuple[int, int] | None
    melds: list[list[Meld]]
    missed_agari_doujun: list[bool]
    missed_agari_riichi: list[bool]
    skip_mjai_logging: bool
    nagashi_eligible: list[bool]
    needs_initialize_next_round: bool
    pending_is_draw: bool
    pending_kan: int | None
    pending_kan_dora_count: int
    pending_oya_won: bool
    player_event_counts: list[int]
    riichi_pending_acceptance: int | None
    riichi_stage: list[int]
    rinshan_draw_count: int
    round_end_scores: list[int]
    round_wind: int
    salt: str
    score_deltas: list[int]
    seed: int
    turn_count: int
    wall_digest: str
    pao: list[dict[int, int]]

    def __init__(
        self,
        game_mode: str | int | None = None,
        skip_mjai_logging: bool = False,
        seed: int | None = None,
        round_wind: int | None = None,
        rule: GameRule | SanmaRule | str | None = None,
    ) -> None:
        """game_mode: "4p-single" / "4p-east" / "4p-half" (or RiichiEnv's "4p-red-..." names), "3p-...".
        rule: a GameRule or a preset name ("renmei", "saikouisen", "kyoukai", "wrc", "tenhou", "mjsoul").
        For 3-player modes, a SanmaRule or "zan" (ZAN league rule; docs/sanma_zan_design.md)."""
    @property
    def sanma_rule(self) -> SanmaRule | None: ...
    @property
    def last_error(self) -> str | None: ...
    def chips(self) -> list[int]:
        """ZAN games only: chip changes of the game by seat."""
    def zan_chips(self) -> dict[str, list[int]]:
        """ZAN games only: chips by seat, split into total, bonus, tobi and settle."""
    def zan_rounds_ended(self) -> int:
        """ZAN games only: number of rounds whose result has been decided (increments before all-last continue/end)."""
    def zan_settlement_now(self) -> list[int] | None:
        """ZAN games only: settlement chips by seat if the game ended with current scores, or None if out of table."""
    def set_zan_seat_draw_order(self, enabled: bool) -> None:
        """ZAN games only: enable or disable per-seat draw queues (call before reset)."""
    def zan_seat_draw_order(self) -> bool:
        """ZAN games only: whether per-seat draw queues are enabled."""
    def zan_wins(self) -> list[dict[str, Any]]:
        """ZAN games only: the wins (and nagashi) of the game."""
    def zan_inputs(self, obs: Observation3P) -> dict[str, Any]:
        """ZAN games only: the AI input tokens for an observation (docs/sanma_zan_ai_design.md)."""
    def zan_inputs_profile(self, obs: Observation3P, check: bool = False) -> dict[str, float]:
        """ZAN games only: seconds `zan_inputs` spends in each part for this observation (and `total`).
        With `check`, also `good_rate_checked` and `good_rate_mismatch` (fast and reference calculation compared)."""
    @property
    def game_mode(self) -> int: ...
    @property
    def rule(self) -> GameRule: ...
    def scores(self) -> list[int]: ...
    def points(self) -> list[float]:
        """(score - return score) / 1000 + rank points, from the rule. ZAN games: the chips."""
    def ranks(self) -> list[int]: ...
    def reset(
        self, oya: int | None = None, honba: int | None = None, *args: Any, **kwargs: Any
    ) -> dict[int, Observation]:
        """ZAN games also take start_oya, start_round_wind and chips to restart a round mid-game.
        ZAN winds are East and South only."""
    def step(self, actions: dict[int, Action | Action3P]) -> dict[int, Observation]: ...
    def done(self) -> bool: ...
    def get_observations(self, players: list[int] | None = None) -> dict[int, Observation]: ...
    def ai_tokens(self, obs: Observation) -> dict[str, Any]:
        """
        Phase-1 AI tokens for an observation this game gave to a player.

        The rule and the game length are this game's own. Tokens are little-endian float32
        bytes (``numpy.frombuffer(b, dtype="<f4")``), and candidates come with their actions:

        - ``round``: round token (49)
        - ``players``: player tokens (4 x 17), in the order self, shimocha, toimen, kamicha
        - ``discard_actions``, ``discard_tsumogiri``, ``discard_tokens``: discard candidates (n x 239)
        - ``call_actions``, ``call_discards``, ``call_tokens``: call candidates (n x 282, pass included;
          ``call_discards`` is None for pass and daiminkan)
        - ``kan_actions``, ``kan_tokens``: ankan / kakan candidates (n x 224)
        - ``dims``: the token widths

        The push degree and the declaration kind are added by the caller. Four-player games only.
        """
        ...
    def ai_river(self, obs: Observation) -> dict[str, Any]:
        """
        River information of an observation this game gave to a player. Four-player games only.

        Every table is raw ``uint8`` bytes (``numpy.frombuffer(b, dtype="u1").reshape(shapes[name])``)
        and ``shapes`` holds the shape of each. Shapes are in the order shimocha, toimen, kamicha
        (relative to the observer, or to the discarder for ``river_danger``). Combo counts are in the
        order ryanmen, kanchan, penchan, shanpon, tanki, and are counts as they are (not normalised).

        - ``danger`` (34, 3, 5): the observer's own discard tile against each opponent, counted with the
          observer's hand as seen (the same as the danger in ``ai_tokens``)
        - ``discard_safe`` / ``call_safe`` / ``kan_safe`` (n, 4): for each candidate of ``ai_tokens``
          (same order), the number of tiles left in hand that are safe (all five counts 0) against the
          shimocha, toimen, kamicha, and against all three
        - ``visible`` (34, 5): how an opponent sees the observer's tile, counted with the tiles everyone
          sees only (the observer's hand is not used) and the observer's own furiten
        - ``river_seats`` / ``river_tiles`` / ``river_tsumogiri`` (n,): every discard of the round in
          order: the seat, the tile (0-135) and whether it was tsumogiri
        - ``river_danger`` (n, 3, 5): for each discard, its combo counts against the three other seats
          (the discarder's shimocha, toimen, kamicha), counted when it was discarded with the tiles
          everyone saw right before it. The same in every observer's view
        - ``hard_shape`` (3, 34): 1 on the tiles near what a riichi opponent discarded before the riichi
          tile (within two of a number tile; the riichi tile itself and honors do not count)
        - ``harai`` (3, 34, 23): per opponent and tile that would complete the shape. Kanchan harai
          [0:9], penchan harai [9:18], toitsu harai [18:23]; each is the count, then the details of the
          first and second harai: interval (the difference of the two discards' numbers among that
          player's discards), inner (the first tile is nearer to 5), outer (it is farther), and the
          number of that tile seen when the first tile was discarded (the toitsu harai has the interval
          and the seen number only, and the seen number includes the first tile)
        - ``shapes``: the shape of each table
        """
        ...
    def ai_inputs(self, obs: Observation, draw_max_shanten: int | None = None) -> dict[str, Any]:
        """
        Inputs of the redesigned models for an observation this game gave to a player. Four-player games only.

        Token tables are little-endian float32 bytes: ``round`` (ROUND_DIM), ``players`` (4 x PLAYER_DIM; self,
        shimocha, toimen, kamicha), ``discards`` (``n_discards`` x DISCARD_DIM, in the order discarded),
        ``melds`` (``n_melds`` x MELD_DIM), ``kinds`` (34 x KIND_DIM), ``cand`` (``n_cands`` x CAND_DIM).
        ``blocks`` is uint8 (``n_cands`` x BLOCK_DIM). ``cand_kinds`` (0 discard, 1 riichi and discard, 2 ankan,
        3 kakan, 4 kyushu, 5 pass, 6 chi and discard, 7 pon and discard, 8 daiminkan), ``cand_first`` (the action
        to give first) and ``cand_second`` (the tile to discard next, or None) describe each candidate. Wins
        (tsumo, ron) are not candidates. Dimensions and named groups come from ``ai_inputs_layout()``.
        """
        ...
    def ai_shape(self, obs: Observation, draw_max_shanten: int | None = None) -> dict[str, Any]:
        """
        Hand shape of every candidate of an observation this game gave to a player. Four-player games only.

        ``out["discard"]`` / ``out["call"]`` / ``out["kan"]`` are lists with one dict per candidate, in the
        order of ``ai_tokens`` (pass included in ``call``). A candidate is the 13 tiles after it (after the
        call and its discard; the hand as it is for pass). Every table is raw little-endian bytes
        (``numpy.frombuffer`` with the dtype below, reshaped to ``cand["shapes"][name]``). ``out["combo_columns"]``
        names the columns of ``combos``. Color is 0 manzu, 1 pinzu, 2 souzu, 3 honors; the block kinds, in this
        order, are shuntsu, koutsu, ryanmen, kanchan, penchan, toitsu, isolated. "Remaining" is 4 minus the
        tiles the player sees (the player's own hand and melds, every discard, melds and dora indicator).

        - ``shanten`` (3,) int16: general, chiitoitsu, kokushi (99 when the form cannot be); ``min_shanten``
        - ``ukeire`` (3, 34) uint8: remaining tiles that advance each form; ``tenpai``
        - ``wait_kinds`` / ``waits`` (34,) uint8: for a tenpai hand, the waiting kinds (0/1) and their remaining
          tiles; ``furiten`` (the waits include a tile the player discarded or passed, or this candidate's own
          discard); ``good_shape`` (waits x 4 minus the tiles the player's own hand and melds use is at least 6)
        - ``split_color`` (S,) uint8, ``split_counts`` (S, 7), ``split_pos`` (S, 7, 9), ``split_uke`` (S, 6, 9):
          every split of every color. Positions are 0-8 in the color (ryanmen 0-5 for 2-3..7-8, penchan 0 for 12
          and 1 for 89, honors 0-6). The six ukes: shuntsu by a taatsu (horizontal), koutsu by a pair (vertical),
          taatsu by an isolated tile (horizontal) and the uke of the taatsu it makes, pair by an isolated tile
          (vertical) and the uke of the pair it makes; the values are remaining tiles. A color with no tiles has
          one empty split. ``split_offsets`` is the row of the first split of each color
        - ``meld_pos`` (4, 2, 9) uint8: melds by color: [shuntsu positions, koutsu positions (kans included)]
        - ``combos`` (C, 17) int16: every whole-hand combination (one split per color), the fewest shanten first;
          columns in ``combo_columns``. ``pick_*`` is the split number inside that color. weak_* is -1 when
          there is no taatsu or pair
        - ``draw`` (34, 7) int16: per tile kind that can be drawn: remaining, shanten after drawing and discarding
          the best tile (-1 when the draw wins), ukeire total, tenpai, good shape, class bits (1 advance, 2 improve,
          4 good tenpai by advancing, 8 good tenpai while staying tenpai), discard kind (-1 for none). Zeros
          (discard -1) for a tile that cannot be drawn
        - ``draw_summary`` (4, 3) float32: for advance / improve / good-by-advance / good-by-staying: kinds, remaining
          tiles, and the rate (remaining tiles / ``unseen_total``; one draw, not the number of draws left)
        - ``draw_analyzed``: False when ``draw_max_shanten`` is given and the shanten of the candidate is
          greater (the draw tables are zeros then)
        - ``unseen_total``, ``shapes``
        """
        ...
    def ai_conditions_now(self) -> dict[str, Any]:
        """``ai_conditions`` of this game's current round (its own rule and game length). Four-player games only."""
        ...
    def mjai_log_from(self, start: int) -> list[dict[str, Any]]:
        """The entries of ``mjai_log`` from index ``start`` on (empty if ``start`` is at or past the end). Only
        those entries are decoded (``mjai_log`` decodes the whole log on every access)."""
        ...
    def ai_truth(self, full: bool = True) -> dict[str, Any]:
        """
        The truth of the current state, for building the targets of a reading model. It reads hidden
        information (every hand, the wall, the ura dora): never use it as an input for playing.
        Four-player games only (``ValueError`` otherwise).

        Per seat (little-endian bytes, ``numpy.frombuffer``; tile kinds are the 34 kinds, 1m first):

        - ``shanten``: list of 4, the minimum of the general, seven-pairs and thirteen-orphans shanten
          (a hand with melds counts as general; -1 for a completed shape).
        - ``hand_counts``: uint8, 4 x 34, closed-hand tiles by kind (meld tiles not included).
        - ``ron``: uint8, 4 x 34, 1 if the seat could ron on that tile if another seat discarded it now
          (a completed shape with a yaku, not furiten; the engine's own check). Non-red tiles.
        - ``ron_tier`` / ``ron_tier_no_ippatsu``: int16, 4 x 34, the tier (the index in the ron payments of
          ``ai_conditions``, for the seat's dealer / non-dealer) of that ron, with the ura dora of a riichi
          seat, honba and sticks excluded; -1 where it is not possible. The first counts ippatsu.
        - ``tsumo_tier``: int16, 4 x 34, the tier of a tsumo win on each wait (ura dora included; ippatsu,
          haitei and rinshan excluded); -1 where the tsumo does not win.
        - ``safe_tiles`` / ``unsafe_tiles``: list of 4, the seat's hand tiles that are safe against all the
          other three seats (every danger combo of the discard is 0), and the others.
        - ``wall_counts``: uint8, 34, the tiles left in the live wall (the dead wall excluded), the same for all seats.

        Ron and tsumo are counted only for a hand of 3n+1 tiles (the seat to discard has 3n+2: shanten and
        counts only). With ``full=False`` they are not counted for any seat (faster): ``ron`` is all 0 and
        every tier -1; the other entries are the same as with ``full=True``.
        """
        ...
    def zentsuppa_action(self, obs: Observation) -> Action:
        """
        The action of the "zentsuppa" machine (a fixed-rule opponent for AI training) for an
        observation this game gave to a player. It is one of the observation's legal actions.

        The rule and the game length are this game's own, and only the observation is used (never
        the hidden state). It always wins (tsumo / ron), never declares nine-kinds-of-terminals,
        declares riichi whenever it is legal, declares a kan when the hand does not get worse,
        and calls (chi / pon) only when the hand has a yaku and gets closer to tenpai. Otherwise it
        discards by shanten and then by the number of tiles that improve the hand.
        Four-player games only (``ValueError`` otherwise).
        """
        ...
    def get_obs_py(self, player_id: int) -> Observation: ...
    def _check_midway_draws(self) -> Any: ...
    def _get_legal_actions(self, player_id: int) -> list[Action]: ...
    def _get_ura_markers(self) -> list[int]: ...
    def _get_ura_markers_u8(self) -> list[int]: ...
    def _get_waits(self, player_id: int) -> list[int]: ...
    def _is_furiten(self, player_id: int) -> bool: ...
    def get_viewer(self) -> GameViewer: ...
    def _reveal_kan_dora(self) -> None: ...
    def apply_event(self, event: dict[str, Any]) -> None:
        """ZAN games (SanmaRule): raises ValueError. Apply an MJAI event to advance the game state.

        Use this for replay parsing and training data generation where
        observations are obtained separately via ``get_observation()``.
        For online inference, prefer ``observe_event()``.
        """
        ...
    def observe_event(self, event: dict[str, Any], player_id: int) -> Observation | None:
        """ZAN games (SanmaRule): raises ValueError.
        Apply an MJAI event and return an Observation if *player_id* needs to act.

        Returns ``None`` for events that never require decisions
        (start_game, start_kyoku, dora, hora, ryukyoku, etc.) and when
        the tracked player has no legal actions after the event.

        This is the recommended API for online inference: feed events
        one at a time and act whenever a non-None observation is returned.
        """
        ...

class Score:
    total: int
    pay_ron: int
    pay_tsumo_oya: int
    pay_tsumo_ko: int

def calculate_score(han: int, fu: int, is_oya: bool, is_tsumo: bool, honba: int, num_players: int = 4) -> Score: ...
def ai_conditions(
    scores: list[int], oya: int, round_wind: int, honba: int, sticks: int, game_mode: int, rule: GameRule
) -> dict[str, Any]:
    """
    Every outcome of a round with its effect: 16 (winner, target) pairs (target == winner is tsumo) times
    every payment that can occur, and the 16 tenpai combinations of an exhaustive draw.
    Not listed: double ron, abortive draws, nagashi mangan, pao, chombo.

    Numbers are little-endian bytes (``numpy.frombuffer``):

    - ``rows``, ``columns``, ``table``: int32, ``rows`` x ``len(columns)``. Columns: kind (0 ron, 1 tsumo,
      2 draw), winner / loser (-1 none), tier, han, fu, tenpai (bit mask by seat), delta0-3 (honba and
      sticks included), score0-3, rank0-3, renchan, game_end, next_round_wind, next_oya, next_honba,
      next_sticks (sticks left when the game ends), end_score0-3, end_rank0-3, end_over_start
      (players at or above the starting score; the end_* columns are 0 unless the game ends).
    - ``end_points``: float64, ``rows`` x 4, the rule's ``points()`` of the final scores (0 unless the game ends).
    - ``groups``: int32, 17 x (first row, row count); group ``winner * 4 + target``, and ``draw_group`` (16).
      Rows of a group are in ascending payment (draws: by tenpai mask).
    - ``current_ranks``: places by the scores before the round.
    - ``views``: for each seat, ``ranks`` (int32, rows), ``gaps`` (int32, rows x 4: own score minus the score
      of the player in each place), ``up`` / ``down`` (17 row numbers, -1 none): the smallest payment row of
      each group that raises / lowers that seat's place.
    """
    ...

def ai_condition_fit(
    scores: list[int],
    oya: int,
    round_wind: int,
    honba: int,
    sticks: int,
    game_mode: int,
    rule: GameRule,
    winner: int,
    target: int,
    han: int,
    fu: int,
    yakuman: bool = False,
) -> int | None:
    """The row number of ``ai_conditions`` a win falls on (han as in WinResult), or None if no such payment exists."""
    ...

def ai_round_progress(obs: Observation) -> dict[str, Any]:
    """
    ``wall_remaining``, ``remaining_draws`` (per seat; nobody calls, nobody declares a kan),
    ``ippatsu`` and ``haitei_seat`` (who draws the last tile).
    """
    ...

def ai_inputs_layout() -> dict[str, Any]:
    """Dimension (``dim``) and named groups (``groups``: (name, start, length)) of each token kind of
    ``RiichiEnv.ai_inputs``, and ``blocks`` (the length of one candidate's block positions)."""
    ...

def ai_round_schedule(game_mode: int, round_wind: int, oya: int, rule: GameRule) -> dict[str, Any]:
    """
    The rounds that follow a round, from plain values: ``remaining`` (rounds after this one, if the dealer
    keeps changing; the extension not counted), ``dealer_turns`` (per seat, this round included),
    ``in_extension`` (south round of an east game / west round of a half game, if the rule has it) and
    ``extension_left`` (rounds left in the extension after this one, None outside it).
    """
    ...

def zan_inputs_batch(envs: list[RiichiEnv], obs: list[Observation3P], threads: int = 0) -> list[dict[str, Any]]:
    """ZAN games only: `RiichiEnv.zan_inputs` for many observations at once, on `threads` threads (0: every core)."""

def zan_step_batch(
    envs: list[RiichiEnv], actions: list[dict[int, Action | Action3P]], threads: int = 0
) -> list[dict[int, Observation3P]]:
    """ZAN games only: `RiichiEnv.step` for many games at once, on `threads` threads (0: every core)."""

def calculate_shanten(hand_tiles: list[int]) -> int: ...
def calculate_shanten_3p(hand_tiles: list[int]) -> int: ...
def check_riichi_candidates(tiles: list[int]) -> list[int]: ...
def parse_hand(hand_str: str) -> tuple[list[int], list[Meld]]: ...
def parse_tile(tile_str: str) -> int: ...
def get_yaku_by_id(id_: int) -> Yaku | None: ...
def get_all_yaku() -> list[Yaku]: ...

__all__ = [
    "Action",
    "Action3P",
    "ActionType",
    "GameRule",
    "WinResult",
    "HandEvaluator",
    "HandEvaluator3P",
    "WinResultContext",
    "WinResultContextIterator",
    "Conditions",
    "Kyoku",
    "KyokuIterator",
    "Meld",
    "MeldType",
    "Observation",
    "Observation3P",
    "Phase",
    "MjSoulReplay",
    "MjaiReplay",
    "RiichiEnv",
    "Score",
    "Wind",
    "calculate_score",
    "calculate_shanten",
    "calculate_shanten_3p",
    "check_riichi_candidates",
    "parse_hand",
    "parse_tile",
    "Yaku",
    "get_yaku_by_id",
    "get_all_yaku",
]

//! 三人打ちの設定（docs/sanma_zan_design.md 3章）。
//!
//! 三人打ちの状態は1つで、ルールの違いは、この設定の項目として持つ。項目は2種類ある。
//!
//! - **もとの8項目**：三人打ちの状態が、四人打ちの設定 [`GameRule`] から読んでいた8項目。同じ名前・同じ意味で持つ。
//! - **新しい項目**：ザンルールとの違い。値 `Current` などは、項目を足す前の三人打ちの動きである。
//!
//! 作り方：
//! - [`SanmaRule::from_game_rule`]：もとの8項目を `GameRule` から写し、新しい項目は、すべて「いまの動き」にする。
//!   三人打ちの対局に `GameRule` を渡したときは、これになり、今までと何も変わらない。
//! - [`SanmaRule::preset`]`("zan")`：ザンルール（docs/sanma_zan_rules.md）。

#[cfg(feature = "python")]
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::rule::GameRule;

macro_rules! sanma_enum {
    ($(#[$m:meta])* $name:ident { $($(#[$vm:meta])* $v:ident = $n:expr),+ $(,)? }) => {
        $(#[$m])*
        #[cfg_attr(
            feature = "python",
            pyclass(module = "riichienv._riichienv", eq, eq_int, from_py_object)
        )]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
        pub enum $name { $($(#[$vm])* $v = $n),+ }
    };
}

sanma_enum!(
    /// 山の作り（牌の集まり、王牌、補充の牌、カンの表示牌をひとまとめにした種類）。
    WallKind {
        /// いまの作り：108枚。王牌14枚（補充8枚、表示牌の幢3つ）。
        Current = 0,
        /// ザンルール：112枚（華牌4枚を含む）。王牌10枚（表示牌の幢1つと補充8枚）。カンの表示牌はツモる山の側。
        Zan = 1,
    }
);

sanma_enum!(
    /// 抜きドラの牌。
    PullTile {
        /// 北。
        North = 0,
        /// 華牌。
        Flower = 1,
    }
);

sanma_enum!(
    /// 抜いたときの補充の牌の扱い。
    PullReplacement {
        /// 嶺上牌。ツモれる山が1枚減る。ツモれる山が0枚なら抜けない。
        Rinshan = 0,
        /// もとのツモ牌の代わり。ツモれる山は減らない。海底でも抜ける。
        StandIn = 1,
    }
);

sanma_enum!(
    /// 抜ける時。
    PullTiming {
        /// いまの動き。
        Current = 0,
        /// ツモった後の切り番だけ。リーチ前は自由、リーチ後は強制。
        AfterDraw = 1,
    }
);

sanma_enum!(
    /// 赤の牌。
    RedFives {
        /// 5筒・5索の各1枚。
        OnePerSuit = 0,
        /// 5筒・5索のすべて。
        All = 1,
    }
);

sanma_enum!(
    /// 槓ドラをめくる時。
    KanDoraTiming {
        /// 暗槓はすぐ。明槓・加槓は、あとでめくる。
        Current = 0,
        /// どのカンも、牌を見せた時にすぐ。
        Immediate = 1,
    }
);

sanma_enum!(
    /// カンできない時。
    KanLimit {
        /// いまの動き。
        Current = 0,
        /// ツモれる山の最後の2枚をツモった人と、ツモれる山が2枚に足りないとき。
        LastTwoDrawable = 1,
    }
);

sanma_enum!(
    /// 点数の数え方。
    Scoring {
        /// 符計算。ツモ損あり。
        FuTsumoLoss = 0,
        /// 点数表（[`SanmaRule::points_table`]）。ツモ損なし。
        Table = 1,
    }
);

sanma_enum!(
    /// 役の表。
    YakuTable {
        /// いまの一覧。
        Current = 0,
        /// ザンルール（docs/sanma_zan_rules.md 5章・13章）。
        Zan = 1,
    }
);

sanma_enum!(
    /// 13翻以上の扱い。
    ThirteenHan {
        /// いまの動き。
        Current = 0,
        /// 役満の点数（役満の祝儀は付かない）。
        YakumanPoints = 1,
    }
);

sanma_enum!(
    /// リーチできる時。
    RiichiWhen {
        /// ツモれる山が3枚以上のとき。
        ThreeDrawable = 0,
        /// ツモ番がなくてもよい。海底牌をツモった人はできない。
        NotHaiteiDrawer = 1,
    }
);

sanma_enum!(
    /// ダブロンの連荘。
    DoubleRonRenchan {
        /// アガった人に親がいれば連荘。
        AnyDealer = 0,
        /// 供託を取る人（放銃者の下家）が親のときだけ連荘。
        HeadWinner = 1,
    }
);

sanma_enum!(
    /// テンパイにならない形。
    TenpaiShape {
        /// いまの動き。
        Current = 0,
        /// 自分の手牌と副露でアガリ牌を使い切った形と、華牌を手に持った手は、テンパイにならない。
        ExcludeSelfUsed = 1,
    }
);

sanma_enum!(
    /// 流し。
    Nagashi {
        /// 流し満貫（いまの動き）。
        Mangan = 0,
        /// 役満。アガリとしての扱いは、流しの5つの項目で決める。
        Yakuman = 1,
    }
);

sanma_enum!(
    /// トビ。
    Bust {
        /// 0点未満。
        BelowZero = 0,
        /// 0点以下。
        ZeroOrBelow = 1,
    }
);

sanma_enum!(
    /// オーラスの親。
    AllLastDealer {
        /// トップ目で40,000点以上の親が連荘の条件を満たしたら、自動で終わる。
        Current = 0,
        /// トップ目なら、続けるか終えるかを選べる。トップ目でなければ続行。
        Choose = 1,
    }
);

sanma_enum!(
    /// 選べない行動を渡したとき。
    IllegalAction {
        /// チョンボ（点数を動かす）。
        Chombo = 0,
        /// エラー（状態は変えない）。
        Error = 1,
    }
);

sanma_enum!(
    /// 成績の数え方。
    Results {
        /// 順位点（35,000点返し、+40／0／▲40）。
        RankPoints = 0,
        /// チップ（[`SanmaRule::chip_end_second`] などの表と、祝儀の枚数）。
        Chips = 1,
    }
);

/// 点数表の1行：翻数ごとの、親ロン・親ツモ（1人あたり）・子ロン・子ツモ（子の払い）・子ツモ（親の払い）。
pub type PointsRow = [i32; 5];

/// 三人打ちの設定。
#[cfg_attr(
    feature = "python",
    pyclass(module = "riichienv._riichienv", get_all, set_all, eq, from_py_object)
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SanmaRule {
    // ---- もとの8項目（GameRule と同じ名前・同じ意味） ----
    pub kuikae_forbidden: bool,
    pub allows_ron_on_ankan_for_kokushi_musou: bool,
    pub is_kokushi_musou_13machi_double: bool,
    pub is_suuankou_tanki_double: bool,
    pub is_junsei_chuurenpoutou_double: bool,
    pub is_daisuushii_double: bool,
    pub yakuman_pao_is_liability_only: bool,
    pub dealer_first_discard_is_tedashi: bool,

    // ---- 牌と山 ----
    pub wall: WallKind,
    pub pull_tile: PullTile,
    /// 抜いた牌へのロン（搶槓のようなロン）ができるか。
    pub ron_on_pull: bool,
    pub pull_replacement: PullReplacement,
    /// 抜くと、第一巡が終わるか。
    pub pull_ends_first_turn: bool,
    /// 抜くと（ロンがなかったとき）、全員の一発が消えるか。
    pub pull_clears_ippatsu: bool,
    pub pull_timing: PullTiming,
    /// 北が、全員の役牌か（1翻。場風・自風と重ならない）。
    pub north_is_yakuhai: bool,
    pub red_fives: RedFives,
    /// 白ポッチ（白の1枚）があるか。
    pub shiro_pocchi: bool,
    pub kan_dora_timing: KanDoraTiming,
    pub kan_limit: KanLimit,

    // ---- 点数 ----
    pub scoring: Scoring,
    /// 点数表（`scoring` が `Table` のとき）。行は、場ゾロを含まない翻数の1〜13（13は13翻以上と役満）。
    pub points_table: [PointsRow; 13],
    /// 積み棒の額：ロン（放銃者の払い）。
    pub honba_ron: i32,
    /// 積み棒の額：ツモ（1人あたりの払い）。
    pub honba_tsumo_each: i32,
    pub starting_score: i32,
    /// テンパイ料の額（場の合計）。
    pub noten_pool: i32,

    // ---- 役 ----
    pub yaku_table: YakuTable,
    /// 七対子で、同じ牌4枚を対子2つ分として数えるか。
    pub chiitoi_four_of_a_kind: bool,
    pub thirteen_han: ThirteenHan,
    /// 役満が重なったとき、足すか（足さなければ1つ分）。
    pub yakuman_stacking: bool,
    /// パオがあるか。
    pub pao: bool,

    // ---- リーチ ----
    /// リーチ後に、アガリを見送れるか。
    pub riichi_skip_win: bool,
    pub open_riichi: bool,
    pub riichi_when: RiichiWhen,

    // ---- アガリ ----
    pub double_ron_renchan: DoubleRonRenchan,

    // ---- 流局 ----
    pub abortive_draws: bool,
    /// 流局時に、テンパイの人が、宣言するかを選べるか（選べなければ、自動）。
    pub declare_tenpai: bool,
    pub tenpai_shape: TenpaiShape,
    pub nagashi: Nagashi,
    /// 流し（役満）で、親が連荘するか。値なしは、決まっていない（流しが起きたらエラー）。
    pub nagashi_dealer_renchan: Option<bool>,
    /// 流し（役満）で、積み棒が増えるか（偽なら0本場に戻る）。値なしは、決まっていない。
    pub nagashi_honba_increases: Option<bool>,
    /// 流し（役満）で、供託のリーチ棒を、流した人が受け取るか。値なしは、決まっていない。
    pub nagashi_takes_sticks: Option<bool>,
    /// 流し（役満）で、テンパイ料の受け渡しをするか。値なしは、決まっていない。
    pub nagashi_tenpai_payments: Option<bool>,
    /// 流し（役満）の点数に、積み棒の分が加わるか。値なしは、決まっていない。
    pub nagashi_adds_honba: Option<bool>,

    // ---- 半荘 ----
    pub bust: Bust,
    pub west_round: bool,
    pub all_last_dealer: AllLastDealer,
    /// 半荘が終わったときに残ったリーチ棒を、トップが取るか（取らなければ、誰のものにもならない）。
    pub leftover_sticks_to_top: bool,

    // ---- 反則 ----
    pub illegal_action: IllegalAction,

    // ---- 成績 ----
    pub results: Results,
    /// 半荘の終わりの精算：2着の枚数。持ち点の帯ごと（0点以下、千点台、1万点台、…、9万点台以上）。
    /// 値なしの帯は、表にない（その帯で終わったら、決まっていないルールとしてエラー）。
    pub chip_end_second: [Option<i32>; 11],
    /// 半荘の終わりの精算：3着の枚数（同じ帯）。
    pub chip_end_third: [Option<i32>; 11],
    pub chip_ippatsu: i32,
    /// 裏ドラ1枚あたり。
    pub chip_ura: i32,
    pub chip_pocchi: i32,
    pub chip_yakuman_ron: i32,
    pub chip_yakuman_tsumo_each: i32,
    pub chip_bust: i32,
    /// 華牌を4枚抜いてのアガリの祝儀：ロン（放銃者の払い）。
    pub chip_four_flowers_ron: i32,
    /// 華牌を4枚抜いてのアガリの祝儀：ツモ（1人あたり）。
    pub chip_four_flowers_tsumo_each: i32,
}

/// 名前で選べるプリセット（三人打ちの設定だけのもの）。`GameRule` のプリセットの名前は、[`SanmaRule::from_game_rule`] で使う。
pub const SANMA_PRESET_NAMES: [&str; 1] = ["zan"];

/// ザンルールの点数表（docs/sanma_zan_rules.md 6章）。
const ZAN_POINTS: [PointsRow; 13] = [
    [2000, 1000, 1000, 1000, 1000],
    [3000, 2000, 2000, 1000, 1000],
    [6000, 3000, 4000, 1000, 3000],
    [12000, 6000, 8000, 3000, 5000],
    [12000, 6000, 8000, 3000, 5000],
    [18000, 9000, 12000, 4000, 8000],
    [18000, 9000, 12000, 4000, 8000],
    [24000, 12000, 16000, 6000, 10000],
    [24000, 12000, 16000, 6000, 10000],
    [24000, 12000, 16000, 6000, 10000],
    [36000, 18000, 24000, 8000, 16000],
    [36000, 18000, 24000, 8000, 16000],
    [48000, 24000, 32000, 12000, 20000],
];

impl Default for SanmaRule {
    fn default() -> Self {
        Self::from_game_rule(&GameRule::default())
    }
}

impl SanmaRule {
    /// もとの8項目を `rule` から写し、新しい項目は、すべて「いまの動き」の値にする。
    pub fn from_game_rule(rule: &GameRule) -> Self {
        Self {
            kuikae_forbidden: rule.kuikae_forbidden,
            allows_ron_on_ankan_for_kokushi_musou: rule.allows_ron_on_ankan_for_kokushi_musou,
            is_kokushi_musou_13machi_double: rule.is_kokushi_musou_13machi_double,
            is_suuankou_tanki_double: rule.is_suuankou_tanki_double,
            is_junsei_chuurenpoutou_double: rule.is_junsei_chuurenpoutou_double,
            is_daisuushii_double: rule.is_daisuushii_double,
            yakuman_pao_is_liability_only: rule.yakuman_pao_is_liability_only,
            dealer_first_discard_is_tedashi: rule.dealer_first_discard_is_tedashi,
            wall: WallKind::Current,
            pull_tile: PullTile::North,
            ron_on_pull: true,
            pull_replacement: PullReplacement::Rinshan,
            pull_ends_first_turn: true,
            pull_clears_ippatsu: true,
            pull_timing: PullTiming::Current,
            north_is_yakuhai: false,
            red_fives: RedFives::OnePerSuit,
            shiro_pocchi: false,
            kan_dora_timing: KanDoraTiming::Current,
            kan_limit: KanLimit::Current,
            scoring: Scoring::FuTsumoLoss,
            points_table: [[0; 5]; 13],
            honba_ron: 200,
            honba_tsumo_each: 100,
            starting_score: 35000,
            noten_pool: 2000,
            yaku_table: YakuTable::Current,
            chiitoi_four_of_a_kind: false,
            thirteen_han: ThirteenHan::Current,
            yakuman_stacking: true,
            pao: true,
            riichi_skip_win: true,
            open_riichi: false,
            riichi_when: RiichiWhen::ThreeDrawable,
            double_ron_renchan: DoubleRonRenchan::AnyDealer,
            abortive_draws: true,
            declare_tenpai: false,
            tenpai_shape: TenpaiShape::Current,
            nagashi: Nagashi::Mangan,
            nagashi_dealer_renchan: None,
            nagashi_honba_increases: None,
            nagashi_takes_sticks: None,
            nagashi_tenpai_payments: None,
            nagashi_adds_honba: None,
            bust: Bust::BelowZero,
            west_round: true,
            all_last_dealer: AllLastDealer::Current,
            leftover_sticks_to_top: true,
            illegal_action: IllegalAction::Chombo,
            results: Results::RankPoints,
            chip_end_second: [None; 11],
            chip_end_third: [None; 11],
            chip_ippatsu: 0,
            chip_ura: 0,
            chip_pocchi: 0,
            chip_yakuman_ron: 0,
            chip_yakuman_tsumo_each: 0,
            chip_bust: 0,
            chip_four_flowers_ron: 0,
            chip_four_flowers_tsumo_each: 0,
        }
    }

    /// ザンルール（docs/sanma_zan_rules.md）。流しの5つの項目は、仮の値（いまの本体の流し満貫と同じ扱い。ルール表15章）。
    pub fn default_zan() -> Self {
        Self {
            kuikae_forbidden: true,
            allows_ron_on_ankan_for_kokushi_musou: true,
            is_kokushi_musou_13machi_double: false,
            is_suuankou_tanki_double: false,
            is_junsei_chuurenpoutou_double: false,
            is_daisuushii_double: false,
            // パオがないので使われない。
            yakuman_pao_is_liability_only: false,
            // ルールではなく、記録の書き方。天鳳のプリセットと同じ値。
            dealer_first_discard_is_tedashi: GameRule::default_tenhou()
                .dealer_first_discard_is_tedashi,
            wall: WallKind::Zan,
            pull_tile: PullTile::Flower,
            ron_on_pull: false,
            pull_replacement: PullReplacement::StandIn,
            pull_ends_first_turn: false,
            pull_clears_ippatsu: false,
            pull_timing: PullTiming::AfterDraw,
            north_is_yakuhai: true,
            red_fives: RedFives::All,
            shiro_pocchi: true,
            kan_dora_timing: KanDoraTiming::Immediate,
            kan_limit: KanLimit::LastTwoDrawable,
            scoring: Scoring::Table,
            points_table: ZAN_POINTS,
            honba_ron: 1000,
            honba_tsumo_each: 1000,
            starting_score: 50000,
            noten_pool: 2000,
            yaku_table: YakuTable::Zan,
            chiitoi_four_of_a_kind: true,
            thirteen_han: ThirteenHan::YakumanPoints,
            yakuman_stacking: false,
            pao: false,
            riichi_skip_win: false,
            open_riichi: true,
            riichi_when: RiichiWhen::NotHaiteiDrawer,
            double_ron_renchan: DoubleRonRenchan::HeadWinner,
            abortive_draws: false,
            declare_tenpai: true,
            tenpai_shape: TenpaiShape::ExcludeSelfUsed,
            nagashi: Nagashi::Yakuman,
            // 流しのアガリとしての扱いは、利用者の指示（2026-12-10「ほかのルールに準拠で一旦」）で、いまの本体
            // （天鳳・雀魂の設定）の流し満貫と同じ扱いにする：アガリとしない（連荘は親のテンパイだけで決まる）、
            // 流局として積み棒が増える、供託は場に残る、テンパイ料の受け渡しはしない、点数に積み棒の分を足さない。
            nagashi_dealer_renchan: Some(false),
            nagashi_honba_increases: Some(true),
            nagashi_takes_sticks: Some(false),
            nagashi_tenpai_payments: Some(false),
            nagashi_adds_honba: Some(false),
            bust: Bust::ZeroOrBelow,
            west_round: false,
            all_last_dealer: AllLastDealer::Choose,
            leftover_sticks_to_top: false,
            illegal_action: IllegalAction::Error,
            results: Results::Chips,
            // 帯：0点以下、千点台、1万点台、2万、3万、4万、5万、6万、7万、8万、9万点台以上。
            chip_end_second: [
                Some(-12),
                Some(-10),
                Some(-8),
                Some(-6),
                Some(-4),
                Some(-2),
                Some(0),
                Some(2),
                Some(4),
                Some(6),
                Some(8),
            ],
            // ルール表の空欄（3着の6万点台より上）は、値なし。
            chip_end_third: [
                Some(-18),
                Some(-16),
                Some(-14),
                Some(-12),
                Some(-10),
                Some(-8),
                Some(-6),
                None,
                None,
                None,
                None,
            ],
            chip_ippatsu: 1,
            chip_ura: 1,
            chip_pocchi: 1,
            chip_yakuman_ron: 10,
            chip_yakuman_tsumo_each: 5,
            chip_bust: 2,
            chip_four_flowers_ron: 10,
            chip_four_flowers_tsumo_each: 5,
        }
    }

    /// 三人打ちのプリセット。知らない名前なら None。
    pub fn preset(name: &str) -> Option<Self> {
        match name {
            "zan" => Some(Self::default_zan()),
            _ => None,
        }
    }

    /// もとの8項目だけを持つ `GameRule`（ほかの項目は天鳳の値）。三人打ちの状態が、今までどおり
    /// `GameRule` から8項目を読むために使う。
    pub fn to_game_rule(&self) -> GameRule {
        GameRule {
            kuikae_forbidden: self.kuikae_forbidden,
            allows_ron_on_ankan_for_kokushi_musou: self.allows_ron_on_ankan_for_kokushi_musou,
            is_kokushi_musou_13machi_double: self.is_kokushi_musou_13machi_double,
            is_suuankou_tanki_double: self.is_suuankou_tanki_double,
            is_junsei_chuurenpoutou_double: self.is_junsei_chuurenpoutou_double,
            is_daisuushii_double: self.is_daisuushii_double,
            yakuman_pao_is_liability_only: self.yakuman_pao_is_liability_only,
            dealer_first_discard_is_tedashi: self.dealer_first_discard_is_tedashi,
            ..GameRule::default_tenhou()
        }
    }

    /// 項目の組み合わせを確かめる。当てはまる決まりのない組み合わせはエラー（docs/sanma_zan_design.md 3.1）。
    pub fn validate(&self) -> Result<(), String> {
        self.validate_flow()?;
        let flowers = self.wall == WallKind::Zan;
        if flowers && self.pull_tile != PullTile::Flower {
            return Err("wall が Zan（華牌のある山）なら、pull_tile は Flower".into());
        }
        if !flowers && self.pull_tile == PullTile::Flower {
            return Err("pull_tile が Flower なら、wall は Zan（華牌のある山）".into());
        }
        if self.shiro_pocchi && self.red_fives != RedFives::All {
            return Err("shiro_pocchi は、red_fives が All のときだけ（白ポッチで5を選んだときの赤の決まりがない）".into());
        }
        if self.pull_tile == PullTile::Flower && self.ron_on_pull {
            return Err("ron_on_pull は、pull_tile が Flower のときは使えない（華牌はアガリの形に使えない）".into());
        }
        if self.pull_tile == PullTile::North && self.north_is_yakuhai {
            return Err(
                "north_is_yakuhai は、北を抜きドラにしないとき（pull_tile が Flower）だけ".into(),
            );
        }
        if !self.yakuman_stacking
            && (self.is_kokushi_musou_13machi_double
                || self.is_suuankou_tanki_double
                || self.is_junsei_chuurenpoutou_double
                || self.is_daisuushii_double)
        {
            return Err(
                "yakuman_stacking が偽（役満は1つ分）なら、ダブル役満の4項目はすべて偽".into(),
            );
        }
        if !self.pao && self.yakuman_pao_is_liability_only {
            return Err("pao が偽なら、yakuman_pao_is_liability_only も偽".into());
        }
        if self.scoring == Scoring::Table {
            for (i, row) in self.points_table.iter().enumerate() {
                if row.iter().any(|&v| v <= 0) {
                    return Err(format!(
                        "points_table の {} 翻の行に、正でない値がある",
                        i + 1
                    ));
                }
            }
        }
        for (name, v) in [
            ("honba_ron", self.honba_ron),
            ("honba_tsumo_each", self.honba_tsumo_each),
            ("starting_score", self.starting_score),
            ("noten_pool", self.noten_pool),
        ] {
            if v < 0 {
                return Err(format!("{} が負", name));
            }
        }
        Ok(())
    }

    /// 進行ごとに、値を変えられない項目（docs/sanma_zan_design.md 3.3）。
    ///
    /// - 役の表が `Current`（いまの進行）：新しい項目は、どれも「いまの動き」の値でなければならない（いまの
    ///   進行は、新しい項目を読まない）。
    /// - 役の表が `Zan`（ザンルールの進行、state_3p/zan.rs）：進行が1つずつ読む項目（点数表、積み棒、持ち点、
    ///   テンパイ料、オープンリーチ、ダブロンの連荘、テンパイの宣言、トビ、残ったリーチ棒、流しの5項目、
    ///   チップ、精算の表、赤、白ポッチ、七対子の4枚使い、食い換え、国士無双の暗槓へのロン）のほかは、
    ///   プリセット `zan` の値でなければならない。
    fn validate_flow(&self) -> Result<(), String> {
        let me = serde_json::to_value(self).expect("SanmaRule serializes");
        let (reference, free): (Value, &[&str]) = if self.yaku_table == YakuTable::Zan {
            (
                serde_json::to_value(Self::default_zan()).expect("SanmaRule serializes"),
                &[
                    "points_table",
                    "honba_ron",
                    "honba_tsumo_each",
                    "starting_score",
                    "noten_pool",
                    "open_riichi",
                    "double_ron_renchan",
                    "declare_tenpai",
                    "bust",
                    "leftover_sticks_to_top",
                    "nagashi_dealer_renchan",
                    "nagashi_honba_increases",
                    "nagashi_takes_sticks",
                    "nagashi_tenpai_payments",
                    "nagashi_adds_honba",
                    "chip_end_second",
                    "chip_end_third",
                    "chip_ippatsu",
                    "chip_ura",
                    "chip_pocchi",
                    "chip_yakuman_ron",
                    "chip_yakuman_tsumo_each",
                    "chip_bust",
                    "chip_four_flowers_ron",
                    "chip_four_flowers_tsumo_each",
                    "red_fives",
                    "shiro_pocchi",
                    "chiitoi_four_of_a_kind",
                    "kuikae_forbidden",
                    "allows_ron_on_ankan_for_kokushi_musou",
                ],
            )
        } else {
            (
                serde_json::to_value(Self::from_game_rule(&self.to_game_rule()))
                    .expect("SanmaRule serializes"),
                &[
                    "kuikae_forbidden",
                    "allows_ron_on_ankan_for_kokushi_musou",
                    "is_kokushi_musou_13machi_double",
                    "is_suuankou_tanki_double",
                    "is_junsei_chuurenpoutou_double",
                    "is_daisuushii_double",
                    "yakuman_pao_is_liability_only",
                    "dealer_first_discard_is_tedashi",
                ],
            )
        };
        let (Value::Object(a), Value::Object(b)) = (&me, &reference) else {
            return Ok(());
        };
        for (k, v) in a {
            if free.contains(&k.as_str()) {
                continue;
            }
            if b.get(k) != Some(v) {
                let flow = if self.yaku_table == YakuTable::Zan {
                    "ザンルールの進行（yaku_table が Zan）では、この項目はプリセット zan の値でなければならない"
                } else {
                    "いまの進行（yaku_table が Current）は、この項目を読まないので、いまの動きの値でなければならない"
                };
                return Err(format!("{}：{}", k, flow));
            }
        }
        Ok(())
    }

    /// 半荘の終わりの精算の枚数（2着か3着の、終わりの持ち点 `score` の帯）。表にない帯ならエラー。
    pub fn chip_end(&self, place: u8, score: i32) -> Result<i32, String> {
        let band = if score <= 0 {
            0
        } else {
            (score / 10000 + 1).min(10) as usize
        };
        let table = match place {
            2 => &self.chip_end_second,
            3 => &self.chip_end_third,
            _ => return Err(format!("精算の表は2着と3着だけ（{}着）", place)),
        };
        table[band].ok_or_else(|| {
            format!(
                "決まっていないルールに当たった：{}着の{}点の精算の枚数が、表にない",
                place, score
            )
        })
    }

    /// 流し（役満）の5つの項目の値。どれかに値がなければ、決まっていないルールとしてエラー。
    pub fn nagashi_terms(&self) -> Result<[bool; 5], String> {
        match (
            self.nagashi_dealer_renchan,
            self.nagashi_honba_increases,
            self.nagashi_takes_sticks,
            self.nagashi_tenpai_payments,
            self.nagashi_adds_honba,
        ) {
            (Some(a), Some(b), Some(c), Some(d), Some(e)) => Ok([a, b, c, d, e]),
            _ => Err("決まっていないルールに当たった：流し（役満）のアガリとしての扱い（docs/sanma_zan_rules.md 15章）".into()),
        }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("SanmaRule serializes to JSON")
    }

    /// JSON から作る。書いていない項目は「いまの動き」の値（天鳳のもとの8項目）になる。
    pub fn from_json(text: &str) -> Result<Self, String> {
        let rule: Self = serde_json::from_str(text).map_err(|e| e.to_string())?;
        rule.validate()?;
        Ok(rule)
    }
}

/// 赤の牌か（三人打ちの設定の「赤の牌」で決まる）。三人打ちには萬子の5がない。
pub fn is_red(tile: u8, red: RedFives) -> bool {
    match red {
        RedFives::OnePerSuit => matches!(tile, 52 | 88),
        RedFives::All => matches!(tile, 52..=55 | 88..=91),
    }
}

/// 牌を記録（mjai）の文字にする。華牌は `"8z"`、白ポッチは `"Pp"`（設定に白ポッチがあるとき）、赤は `"5pr"`・`"5sr"`。
pub fn tile_to_mjai(tile: u8, rule: &SanmaRule) -> String {
    use crate::state_3p::wall::{SHIRO_POCCHI, is_flower};
    if is_flower(tile) {
        return "8z".to_string();
    }
    if rule.shiro_pocchi && tile == SHIRO_POCCHI {
        return "Pp".to_string();
    }
    if is_red(tile, rule.red_fives) {
        return if tile < 72 { "5pr" } else { "5sr" }.to_string();
    }
    crate::parser::tid_to_mjai(tile, false)
}

/// 列挙の項目なら、渡した値を JSON にする（その列挙の値か、名前の文字列だけを受け付ける）。列挙の項目でなければ None。
#[cfg(feature = "python")]
fn sanma_enum_value(key: &str, value: &Bound<'_, PyAny>) -> Option<PyResult<serde_json::Value>> {
    macro_rules! typed {
        ($t:ty) => {
            Some(if let Ok(v) = value.extract::<$t>() {
                serde_json::to_value(v).map_err(sanma_rule_err)
            } else if let Ok(name) = value.extract::<String>() {
                Ok(serde_json::Value::String(name))
            } else {
                Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "SanmaRule の {} は、{} の値か名前の文字列で渡す",
                    key,
                    stringify!($t)
                )))
            })
        };
    }
    match key {
        "wall" => typed!(WallKind),
        "pull_tile" => typed!(PullTile),
        "pull_replacement" => typed!(PullReplacement),
        "pull_timing" => typed!(PullTiming),
        "red_fives" => typed!(RedFives),
        "kan_dora_timing" => typed!(KanDoraTiming),
        "kan_limit" => typed!(KanLimit),
        "scoring" => typed!(Scoring),
        "yaku_table" => typed!(YakuTable),
        "thirteen_han" => typed!(ThirteenHan),
        "riichi_when" => typed!(RiichiWhen),
        "double_ron_renchan" => typed!(DoubleRonRenchan),
        "tenpai_shape" => typed!(TenpaiShape),
        "nagashi" => typed!(Nagashi),
        "bust" => typed!(Bust),
        "all_last_dealer" => typed!(AllLastDealer),
        "illegal_action" => typed!(IllegalAction),
        "results" => typed!(Results),
        _ => None,
    }
}

#[cfg(feature = "python")]
fn sanma_rule_err(e: impl std::fmt::Display) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(format!("invalid SanmaRule: {}", e))
}

#[cfg(feature = "python")]
#[pymethods]
impl SanmaRule {
    /// `GameRule::default()`（天鳳）からの `from_game_rule`（`preset="zan"` を渡せば、そのプリセット）に、
    /// 与えた項目を上書きして作る。
    #[new]
    #[pyo3(signature = (preset=None, **kwargs))]
    pub fn py_new(
        preset: Option<&str>,
        kwargs: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<Self> {
        let base = match preset {
            None => Self::default(),
            Some(name) => Self::preset(name).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown SanmaRule preset '{}'",
                    name
                ))
            })?,
        };
        let mut doc = serde_json::to_value(base).map_err(sanma_rule_err)?;
        if let Some(kwargs) = kwargs {
            let obj = doc
                .as_object_mut()
                .expect("SanmaRule serializes to an object");
            let json = kwargs.py().import("json")?;
            for (key, value) in kwargs.iter() {
                let key: String = key.extract()?;
                if !obj.contains_key(&key) {
                    return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                        "SanmaRule has no field '{}'",
                        key
                    )));
                }
                // 列挙の項目は、その列挙の値か、名前の文字列（"Zan" など）で渡す。ほかの項目は、JSON に直せる値。
                let v: serde_json::Value = match sanma_enum_value(&key, &value) {
                    Some(r) => r?,
                    None => {
                        let text: String = json.call_method1("dumps", (&value,))?.extract()?;
                        serde_json::from_str(&text).map_err(sanma_rule_err)?
                    }
                };
                obj.insert(key, v);
            }
        }
        let rule: Self = serde_json::from_value(doc).map_err(sanma_rule_err)?;
        rule.validate().map_err(sanma_rule_err)?;
        Ok(rule)
    }

    #[staticmethod]
    #[pyo3(name = "preset")]
    pub fn py_preset(name: &str) -> PyResult<Self> {
        Self::preset(name).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "unknown three-player rule preset '{}' (expected one of {:?})",
                name, SANMA_PRESET_NAMES
            ))
        })
    }

    #[staticmethod]
    #[pyo3(name = "preset_names")]
    pub fn py_preset_names() -> Vec<&'static str> {
        SANMA_PRESET_NAMES.to_vec()
    }

    /// 項目の組み合わせを確かめる（当てはまる決まりのない組み合わせなら ValueError）。
    #[pyo3(name = "validate")]
    pub fn py_validate(&self) -> PyResult<()> {
        self.validate().map_err(sanma_rule_err)
    }

    #[staticmethod]
    #[pyo3(name = "from_game_rule")]
    pub fn py_from_game_rule(rule: GameRule) -> Self {
        Self::from_game_rule(&rule)
    }

    #[pyo3(name = "to_json")]
    pub fn py_to_json(&self) -> String {
        self.to_json()
    }

    #[staticmethod]
    #[pyo3(name = "from_json")]
    pub fn py_from_json(text: &str) -> PyResult<Self> {
        Self::from_json(text).map_err(sanma_rule_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "SanmaRule({})",
            serde_json::to_string(self).expect("SanmaRule serializes")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_game_rule_keeps_the_eight_fields_and_current_behaviour() {
        for rule in [GameRule::default_tenhou(), GameRule::default_mjsoul()] {
            let s = SanmaRule::from_game_rule(&rule);
            let back = s.to_game_rule();
            assert_eq!(back.kuikae_forbidden, rule.kuikae_forbidden);
            assert_eq!(
                back.allows_ron_on_ankan_for_kokushi_musou,
                rule.allows_ron_on_ankan_for_kokushi_musou
            );
            assert_eq!(
                back.is_kokushi_musou_13machi_double,
                rule.is_kokushi_musou_13machi_double
            );
            assert_eq!(back.is_suuankou_tanki_double, rule.is_suuankou_tanki_double);
            assert_eq!(
                back.is_junsei_chuurenpoutou_double,
                rule.is_junsei_chuurenpoutou_double
            );
            assert_eq!(back.is_daisuushii_double, rule.is_daisuushii_double);
            assert_eq!(
                back.yakuman_pao_is_liability_only,
                rule.yakuman_pao_is_liability_only
            );
            assert_eq!(
                back.dealer_first_discard_is_tedashi,
                rule.dealer_first_discard_is_tedashi
            );
            assert_eq!(s.wall, WallKind::Current);
            assert_eq!(
                (
                    s.honba_ron,
                    s.honba_tsumo_each,
                    s.starting_score,
                    s.noten_pool
                ),
                (200, 100, 35000, 2000)
            );
            assert!(s.validate().is_ok());
        }
    }

    #[test]
    fn zan_preset_matches_the_rule_table() {
        let z = SanmaRule::preset("zan").unwrap();
        assert!(z.validate().is_ok());
        assert_eq!(
            (
                z.starting_score,
                z.honba_ron,
                z.honba_tsumo_each,
                z.noten_pool
            ),
            (50000, 1000, 1000, 2000)
        );
        // 点数表（ルール表6章）：子ロン 1翻1,000、4・5翻8,000、6・7翻12,000、8〜10翻16,000、11・12翻24,000、13翻32,000。
        let child_ron: Vec<i32> = z.points_table.iter().map(|r| r[2]).collect();
        assert_eq!(
            child_ron,
            vec![
                1000, 2000, 4000, 8000, 8000, 12000, 12000, 16000, 16000, 16000, 24000, 24000,
                32000
            ]
        );
        // 子ツモ 3翻は、子1,000・親3,000。
        assert_eq!((z.points_table[2][3], z.points_table[2][4]), (1000, 3000));
        // 半荘の終わりの精算（ルール表10章）。
        let second: Vec<i32> = z.chip_end_second.iter().map(|v| v.unwrap()).collect();
        assert_eq!(second, vec![-12, -10, -8, -6, -4, -2, 0, 2, 4, 6, 8]);
        let third: Vec<Option<i32>> = z.chip_end_third.to_vec();
        assert_eq!(
            &third[..7],
            &[
                Some(-18),
                Some(-16),
                Some(-14),
                Some(-12),
                Some(-10),
                Some(-8),
                Some(-6)
            ]
        );
        assert!(
            third[7..].iter().all(|v| v.is_none()),
            "ルール表の空欄は値なし"
        );
        // 帯：0点以下、千点台（1,000〜9,999）、1万点台、…。マイナスは0点以下の帯。
        assert_eq!(z.chip_end(2, -5000), Ok(-12));
        assert_eq!(z.chip_end(2, 0), Ok(-12));
        assert_eq!(z.chip_end(2, 9999), Ok(-10));
        assert_eq!(z.chip_end(2, 10000), Ok(-8));
        assert_eq!(z.chip_end(2, 95000), Ok(8));
        assert_eq!(z.chip_end(3, 52000), Ok(-6));
        assert!(z.chip_end(3, 61000).is_err(), "表にない帯はエラー");
        assert_eq!(
            (z.chip_four_flowers_ron, z.chip_four_flowers_tsumo_each),
            (10, 5)
        );
        // 点数表のすべての行と列（ルール表6章）。
        let table: Vec<[i32; 5]> = z.points_table.to_vec();
        let rows = [
            [2000, 1000, 1000, 1000, 1000],
            [3000, 2000, 2000, 1000, 1000],
            [6000, 3000, 4000, 1000, 3000],
            [12000, 6000, 8000, 3000, 5000],
            [18000, 9000, 12000, 4000, 8000],
            [24000, 12000, 16000, 6000, 10000],
            [36000, 18000, 24000, 8000, 16000],
            [48000, 24000, 32000, 12000, 20000],
        ];
        let han_to_row = [0, 1, 2, 3, 3, 4, 4, 5, 5, 5, 6, 6, 7];
        for (i, &r) in han_to_row.iter().enumerate() {
            assert_eq!(table[i], rows[r], "{} 翻", i + 1);
        }
        // 流しのアガリとしての扱いは、いまの本体の流し満貫と同じ（利用者の指示「ほかのルールに準拠で一旦」）。
        assert_eq!(z.nagashi_terms(), Ok([false, true, false, false, false]));
        let undecided = SanmaRule {
            nagashi_dealer_renchan: None,
            ..z.clone()
        };
        assert!(undecided.nagashi_terms().is_err());
        let decided = SanmaRule {
            nagashi_dealer_renchan: Some(true),
            nagashi_honba_increases: Some(true),
            nagashi_takes_sticks: Some(false),
            nagashi_tenpai_payments: Some(false),
            nagashi_adds_honba: Some(true),
            ..z.clone()
        };
        assert_eq!(
            decided.nagashi_terms(),
            Ok([true, true, false, false, true])
        );
        assert!(SanmaRule::preset("tenhou").is_none());
    }

    #[test]
    fn json_round_trip_and_partial_documents() {
        let z = SanmaRule::default_zan();
        assert_eq!(SanmaRule::from_json(&z.to_json()).unwrap(), z);
        // 書いていない項目は、いまの動き。
        let partial = SanmaRule::from_json(r#"{"kuikae_forbidden": false}"#).unwrap();
        assert!(!partial.kuikae_forbidden);
        assert_eq!(partial.wall, WallKind::Current);
        // いまの進行は新しい項目を読まないので、変えた値は受け付けない（設計書 3.3）。
        assert!(SanmaRule::from_json(r#"{"starting_score": 40000}"#).is_err());
        assert!(SanmaRule::from_json(r#"{"no_such_field": 1}"#).is_err());
    }

    #[test]
    fn red_tiles_pocchi_and_flowers_in_the_record() {
        let zan = SanmaRule::default_zan();
        let now = SanmaRule::default();
        // ザンルールは5筒・5索の8枚すべてが赤。いまの動きは各1枚（52・88）。
        let red: Vec<u8> = (0..140u8).filter(|&t| is_red(t, zan.red_fives)).collect();
        assert_eq!(red, vec![52, 53, 54, 55, 88, 89, 90, 91]);
        let red_now: Vec<u8> = (0..140u8).filter(|&t| is_red(t, now.red_fives)).collect();
        assert_eq!(red_now, vec![52, 88]);
        assert_eq!(tile_to_mjai(55, &zan), "5pr");
        assert_eq!(tile_to_mjai(55, &now), "5p");
        assert_eq!(tile_to_mjai(89, &zan), "5sr");
        // 白ポッチ（127）は "Pp"、ほかの白は "P"。白ポッチのない設定では、ただの白。
        assert_eq!(tile_to_mjai(127, &zan), "Pp");
        assert_eq!(tile_to_mjai(124, &zan), "P");
        assert_eq!(tile_to_mjai(127, &now), "P");
        // 華牌は4枚とも "8z"。
        for t in 136..140 {
            assert_eq!(tile_to_mjai(t, &zan), "8z");
        }
        // 読み戻し：白ポッチは127、華牌は136、"P" は白ポッチでない白（124）。
        assert_eq!(crate::parser::mjai_to_tid("Pp"), Some(127));
        assert_eq!(crate::parser::mjai_to_tid("8z"), Some(136));
        assert_eq!(crate::parser::mjai_to_tid("P"), Some(124));
    }

    #[test]
    fn combinations_without_a_rule_are_rejected() {
        let zan_wall_with_north = SanmaRule {
            wall: WallKind::Zan,
            ..SanmaRule::default()
        };
        assert!(zan_wall_with_north.validate().is_err());
        let ron_on_flower = SanmaRule {
            ron_on_pull: true,
            ..SanmaRule::default_zan()
        };
        assert!(ron_on_flower.validate().is_err());
        let negative = SanmaRule {
            noten_pool: -1,
            ..SanmaRule::default()
        };
        assert!(negative.validate().is_err());
        let flower_without_flowers = SanmaRule {
            pull_tile: PullTile::Flower,
            ..SanmaRule::default()
        };
        assert!(flower_without_flowers.validate().is_err());
        let pocchi_without_all_red = SanmaRule {
            shiro_pocchi: true,
            ..SanmaRule::default()
        };
        assert!(pocchi_without_all_red.validate().is_err());
        let empty_table = SanmaRule {
            scoring: Scoring::Table,
            ..SanmaRule::default()
        };
        assert!(empty_table.validate().is_err());
        // それ以外の項目は、別々に切り替えられる。
        let north_both = SanmaRule {
            north_is_yakuhai: true,
            ..SanmaRule::default()
        };
        assert!(north_both.validate().is_err());
        let one_yakuman_with_doubles = SanmaRule {
            yakuman_stacking: false,
            ..SanmaRule::from_game_rule(&GameRule::default_mjsoul())
        };
        assert!(one_yakuman_with_doubles.validate().is_err());
        let liability_without_pao = SanmaRule {
            pao: false,
            ..SanmaRule::from_game_rule(&GameRule::default_mjsoul())
        };
        assert!(liability_without_pao.validate().is_err());
        // いまの進行（役の表が Current）では、新しい項目は変えられない。
        let mixed = SanmaRule {
            open_riichi: true,
            declare_tenpai: true,
            ..SanmaRule::default()
        };
        assert!(mixed.validate().is_err());
        // ザンルールの進行では、進行が1つずつ読む項目は変えられる。読まない項目は変えられない。
        let zan_variant = SanmaRule {
            open_riichi: false,
            declare_tenpai: false,
            starting_score: 40000,
            bust: Bust::BelowZero,
            ..SanmaRule::default_zan()
        };
        assert!(zan_variant.validate().is_ok());
        let zan_west = SanmaRule {
            west_round: true,
            ..SanmaRule::default_zan()
        };
        assert!(zan_west.validate().is_err());
    }
}

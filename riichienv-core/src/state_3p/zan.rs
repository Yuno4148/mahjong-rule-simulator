//! ザンルールの局の進み（docs/sanma_zan_design.md 5章・6章の区切り3・4・5）。
//!
//! 三人打ちの設定の役の表が `YakuTable::Zan` のとき、`step`・選べる行動・局の始まりは、ここの関数が受け持つ
//! （設計書 3.3）。いまの動きの進行（mod.rs・legal_actions.rs）には、手を入れていない。
//!
//! ルールの出どころは docs/sanma_zan_rules.md。「読み」と書いた所は、ルール表の「この文書を書いた者の読み」の行。

use std::collections::HashMap;

use serde_json::{Map, Value};

use super::{GameState3P, NP};
use crate::action::{Action, ActionType, Phase};
use crate::rule_3p::{Bust, DoubleRonRenchan, YakuTable, tile_to_mjai};
use crate::state_3p::wall::{SHIRO_POCCHI, is_flower};
use crate::types::{Meld, MeldType, TILE_MAX, WinResult};
use crate::yaku::{ID_IPPATSU, ID_KOKUSHI};
use crate::zan_eval::{self, ID_NAGASHI_YAKUMAN, ID_TEZUMARI, ZanContext, ZanWin};

/// 局の中の場面（行動の場面 `Phase::WaitAct` の中を分ける）。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ZanStage {
    /// ふつうの打牌の流れ。
    #[default]
    Play,
    /// 白ポッチのアガリ牌の選択（裏ドラ表示牌を見せた後）。待ちの牌の種類。
    Pocchi { waits: Vec<u8> },
    /// 流局時のテンパイの宣言（東家・南家・西家の順）。
    Declare,
    /// オーラスの親の、続けるか終えるかの選択。
    AllLast,
}

/// 1つのアガリ（流しを含む）の記録。チップと成績に使う。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ZanWinRecord {
    /// 半荘の何局目か（0から）。
    pub round: u32,
    pub winner: u8,
    /// 放銃者（ツモと流しは None）。
    pub loser: Option<u8>,
    /// 役（番号、翻数）。
    pub yaku: Vec<(u32, u32)>,
    /// 点数表の翻数（役満・手詰まり放銃・流しは13）。
    pub han: u32,
    /// 本物の役満（役満の祝儀の対象。数え役満・手詰まり放銃は入らない）。
    pub yakuman: bool,
    pub tezumari: bool,
    pub ippatsu: bool,
    pub ura: u32,
    pub pocchi: bool,
    pub flowers: u8,
    /// このアガリでの持ち点の増減（席ごと。積み棒と供託を含む）。
    pub points: [i32; NP],
    /// このアガリでのチップの増減（席ごと）。
    pub chips: [i32; NP],
}

/// 捨て牌1枚の記録（対局AIの入力。docs/sanma_zan_ai_design.md 3.3・6.1）。
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ZanDiscard {
    pub seat: u8,
    pub tile: u8,
    /// 局の中で何枚目の捨て牌か（0から）。
    pub order: u16,
    pub tsumogiri: bool,
    /// リーチの宣言牌か。
    pub riichi_declaration: bool,
    /// 他家にポン・カンされたか。
    pub called: bool,
    /// 切られた時点で全員に見えていた牌と、その時点の現物・スジで数えた、各席（席の番号順）に当たりえたコンボ数
    /// （両面・嵌張・辺張・シャンポン・単騎）。切った本人の所は0。
    pub danger: [[u8; 5]; NP],
}

/// ザンルールの局と半荘の状態。
#[derive(Debug, Clone, Default)]
pub struct ZanRound {
    pub stage: ZanStage,
    /// 半荘のチップの増減（席ごと）。
    pub chips: [i32; NP],
    /// オープンリーチが成立した席。
    pub open_riichi: [bool; NP],
    /// いま宣言中のリーチがオープンリーチか。
    pub declaring_open: bool,
    /// 同巡フリテン（アガリ牌を見送ってから、次に自分が取牌するまで）。
    pub same_turn_furiten: [bool; NP],
    /// この局で、1度でもツモったか（人和の判定）。
    pub has_drawn: [bool; NP],
    /// この局で、ポン・カン（暗槓を含む）があったか。
    pub calls_happened: bool,
    /// いまのツモ牌は、カンの補充の牌か（華牌の補充の牌は、もとの牌の扱いを引き継ぐ）。
    pub draw_rinshan: bool,
    /// いまのツモ牌は、海底牌か。
    pub draw_haitei: bool,
    /// ポンの直後の切り番：ポンした牌の種類（食い換えで切れない種類）。
    pub after_pon: Option<u8>,
    /// この局のカンの回数。
    pub kan_count: u8,
    /// いまの捨て牌は、手詰まりの打牌か。
    pub tezumari_discard: bool,
    /// いまの捨て牌は、局の最後の打牌（河底牌）か。
    pub houtei_discard: bool,
    /// 流局時のテンパイの宣言（席ごと。None はまだ）。
    pub declared: [Option<bool>; NP],
    /// 流局の流しの成立者。
    pub nagashi: Vec<u8>,
    /// この局で加点した人（飛び賞の受け取り手）。
    pub gainers: [bool; NP],
    /// オーラスの選択を待っている次の局の積み棒。
    pub pending_honba: u8,
    /// 半荘のアガリの記録（流しを含む）。
    pub wins: Vec<ZanWinRecord>,
    /// 半荘の終わりの順位（席。1着から）。
    pub final_ranks: Option<[u8; NP]>,
    /// 起親の席と、最初の場風（半荘の最初の局で決まる）。
    pub start: Option<(u8, u8)>,
    /// この局の捨て牌の記録。
    pub river: Vec<ZanDiscard>,
    /// 各席に対する現物のうち、局の終わりまで続くもの（その席が捨てた牌、その席のリーチの後に通った牌）。牌の種類のビット。
    pub genbutsu_keep: [u64; NP],
    /// 各席に対する現物のうち、その席の最後の打牌の後に通った牌（その席が次にツモるか、ポン・カンするまで）。
    pub genbutsu_temp: [u64; NP],
    /// 半荘のチップの内訳：祝儀（アガリと流し）、飛び賞、精算。合計は `chips`。
    pub chips_bonus: [i32; NP],
    pub chips_tobi: [i32; NP],
    pub chips_settle: [i32; NP],
    /// 白ポッチのアガリ牌を選ぶ場面で、見せた裏ドラ表示牌。
    pub ura_shown: Vec<u8>,
    /// この局が連荘の局か。
    pub renchan: bool,
    /// 裏ドラを数えない判定にする（対局AIの入力で、見えない裏ドラを使わないため）。
    pub hide_ura: bool,
    /// 応答を待っている打牌（席、牌の種類）。通ったら、ほかの席の現物に加える。
    pub pending_pass: Option<(u8, u8)>,
    /// 半荘で始めた局の数。
    pub rounds_started: u32,
    /// 半荘の流局ごとの、実際の形のテンパイ（リーチを含む。席の番号順）。宣言したテンパイは `draw_log`。
    pub tenpai_actual_log: Vec<Vec<bool>>,
}

impl ZanRound {
    fn reset_round(&mut self) {
        self.stage = ZanStage::Play;
        self.open_riichi = [false; NP];
        self.declaring_open = false;
        self.same_turn_furiten = [false; NP];
        self.has_drawn = [false; NP];
        self.calls_happened = false;
        self.draw_rinshan = false;
        self.draw_haitei = false;
        self.after_pon = None;
        self.kan_count = 0;
        self.tezumari_discard = false;
        self.houtei_discard = false;
        self.declared = [None; NP];
        self.nagashi.clear();
        self.gainers = [false; NP];
        self.pending_honba = 0;
        self.river.clear();
        self.genbutsu_keep = [0; NP];
        self.genbutsu_temp = [0; NP];
        self.ura_shown.clear();
        self.renchan = false;
        self.pending_pass = None;
    }
}

/// ロンを確かめる場面。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RonKind {
    Discard,
    Chankan,
    AnkanKokushi,
}

fn kind_of(t: u8) -> u8 {
    t / 4
}

fn is_yaochuu_kind(k: u8) -> bool {
    k >= 27 || k.is_multiple_of(9) || k % 9 == 8
}

fn same_action(a: &Action, b: &Action) -> bool {
    let mut ca = a.consume_tiles.clone();
    ca.sort();
    let mut cb = b.consume_tiles.clone();
    cb.sort();
    a.action_type == b.action_type && a.tile == b.tile && ca == cb
}

impl GameState3P {
    /// ザンルールの進行で動くか（設定の役の表が `Zan`）。
    pub fn is_zan(&self) -> bool {
        self.sanma.yaku_table == YakuTable::Zan
    }

    fn zan_mjai(&self, t: u8) -> String {
        tile_to_mjai(t, &self.sanma)
    }

    fn zan_log(&mut self, fields: Vec<(&str, Value)>) {
        if self.skip_mjai_logging {
            return;
        }
        let mut ev = Map::new();
        for (k, v) in fields {
            ev.insert(k.to_string(), v);
        }
        self._push_mjai_event(Value::Object(ev));
    }

    fn zan_fail(&mut self, msg: String) {
        self.last_error = Some(msg);
    }

    /// 決まっていないルールに当たった：対局を止める。
    fn zan_stop(&mut self, msg: String) {
        self.last_error = Some(msg);
        self.is_done = true;
        self.active_players.clear();
    }

    fn seat_wind_kind(&self, pid: u8) -> u8 {
        27 + ((pid as usize + NP - self.oya as usize) % NP) as u8
    }

    fn ura_indicators(&self) -> Vec<u8> {
        (0..self.wall.dora_indicators.len())
            .map(|i| self.wall.ura_indicator_tiles[i])
            .collect()
    }

    fn waits_of(&self, pid: u8) -> Vec<u8> {
        let p = &self.players[pid as usize];
        zan_eval::waits(&p.hand, &p.melds, &self.sanma)
    }

    fn waits_after_discard(&self, pid: u8, tile: u8) -> Vec<u8> {
        let p = &self.players[pid as usize];
        let mut hand = p.hand.clone();
        if let Some(i) = hand.iter().position(|&x| x == tile) {
            hand.remove(i);
        }
        zan_eval::waits(&hand, &p.melds, &self.sanma)
    }

    /// 自分の捨て牌（ポン・カンされた牌を含む）にアガリ牌があるか。
    fn discard_furiten(&self, pid: u8, waits: &[u8]) -> bool {
        self.players[pid as usize]
            .discards
            .iter()
            .any(|&d| waits.contains(&kind_of(d)))
    }

    fn is_menzen(&self, pid: u8) -> bool {
        self.players[pid as usize]
            .melds
            .iter()
            .all(|m| m.meld_type == MeldType::Ankan)
    }

    /// フリテンでないオープンリーチの人のアガリ牌の種類（席 `pid` から見た他家の分）。
    fn open_riichi_waits_against(&self, pid: u8) -> Vec<u8> {
        self.open_riichi_waits_with(pid, false)
    }

    /// `with_pending` なら、宣言中のオープンリーチ（宣言牌が鳴かれれば成立する）も、成立したものとして数える。
    fn open_riichi_waits_with(&self, pid: u8, with_pending: bool) -> Vec<u8> {
        let mut out = Vec::new();
        for q in 0..NP as u8 {
            let pending = with_pending
                && self.zan.declaring_open
                && self.riichi_pending_acceptance == Some(q);
            if q == pid || !(self.zan.open_riichi[q as usize] || pending) {
                continue;
            }
            let w = self.waits_of(q);
            if self.discard_furiten(q, &w) {
                continue; // フリテンのオープンリーチの待ちの牌は切れる（読み）
            }
            out.extend(w);
        }
        out
    }

    fn zan_context(&self, pid: u8, tsumo: bool) -> ZanContext {
        let p = &self.players[pid as usize];
        let riichi = p.riichi_declared;
        ZanContext {
            tsumo,
            riichi: riichi && !p.double_riichi_declared,
            double_riichi: riichi && p.double_riichi_declared,
            open_riichi: riichi && self.zan.open_riichi[pid as usize],
            ippatsu: riichi && p.ippatsu_cycle,
            seat_wind: self.seat_wind_kind(pid),
            round_wind: 27 + self.round_wind,
            dora_indicators: self.wall.dora_indicators.clone(),
            ura_indicators: if riichi && !self.zan.hide_ura {
                self.ura_indicators()
            } else {
                Vec::new()
            },
            flowers: p.kita_tiles.len() as u8,
            ..Default::default()
        }
    }

    /// 自分のツモ牌でアガれるか（アガリの判定の結果）。
    fn tsumo_eval(&self, pid: u8, win_tile: u8, hand_without: &[u8]) -> ZanWin {
        let p = &self.players[pid as usize];
        let mut ctx = self.zan_context(pid, true);
        ctx.rinshan = self.zan.draw_rinshan;
        ctx.haitei = self.zan.draw_haitei && !self.zan.draw_rinshan;
        let first = p.discards.is_empty() && !self.zan.calls_happened;
        ctx.tenhou = first && pid == self.oya;
        ctx.chiihou = first && pid != self.oya;
        zan_eval::evaluate(hand_without, &p.melds, win_tile, &ctx, &self.sanma)
    }

    fn hand_without(&self, pid: u8, tile: u8) -> Vec<u8> {
        let mut h = self.players[pid as usize].hand.clone();
        if let Some(i) = h.iter().position(|&x| x == tile) {
            h.remove(i);
        }
        h
    }

    /// 他家の牌 `tile` で、席 `q` がロンできるか。できればアガリの判定の結果。
    fn ron_eval(&self, q: u8, tile: u8, kind: RonKind) -> Option<ZanWin> {
        let p = &self.players[q as usize];
        if p.hand.iter().any(|&t| is_flower(t)) {
            return None;
        }
        let w = self.waits_of(q);
        if !w.contains(&kind_of(tile)) {
            return None;
        }
        if self.discard_furiten(q, &w) || self.zan.same_turn_furiten[q as usize] {
            return None;
        }
        let mut ctx = self.zan_context(q, false);
        ctx.houtei = kind == RonKind::Discard && self.zan.houtei_discard;
        ctx.chankan = kind == RonKind::Chankan;
        ctx.renhou = kind == RonKind::Discard
            && q != self.oya
            && !self.zan.has_drawn[q as usize]
            && !self.zan.calls_happened;
        let r = zan_eval::evaluate(&p.hand, &p.melds, tile, &ctx, &self.sanma);
        if !r.is_win {
            return None;
        }
        if kind == RonKind::AnkanKokushi
            && (!self.sanma.allows_ron_on_ankan_for_kokushi_musou
                || !r.yaku.iter().any(|&(id, _)| id == ID_KOKUSHI))
        {
            return None;
        }
        Some(r)
    }

    /// カンの表示牌をめくれるか（場のカンが4回未満、ツモれる山が2枚以上、補充の牌が残っている）。
    fn kan_possible(&self) -> bool {
        self.zan.kan_count < 4 && self.wall.drawable_count >= 2 && self.wall.rinshan_draw_count < 8
    }

    // ------------------------------------------------------------------
    // 選べる行動
    // ------------------------------------------------------------------

    /// ザンルールの選べる行動。
    pub fn zan_legal_actions(&self, pid: u8) -> Vec<Action> {
        if self.is_done {
            return Vec::new();
        }
        match self.phase {
            Phase::WaitResponse => self.current_claims.get(&pid).cloned().unwrap_or_default(),
            Phase::WaitAct => {
                if pid != self.current_player {
                    return Vec::new();
                }
                match &self.zan.stage {
                    ZanStage::Pocchi { waits } => waits
                        .iter()
                        .map(|&k| {
                            Action::new(ActionType::PocchiWin, Some(k * 4), vec![], Some(pid))
                        })
                        .collect(),
                    ZanStage::Declare => vec![
                        Action::new(ActionType::DeclareTenpai, None, vec![], Some(pid)),
                        Action::new(ActionType::DeclareNoten, None, vec![], Some(pid)),
                    ],
                    ZanStage::AllLast => vec![
                        Action::new(ActionType::ContinueGame, None, vec![], Some(pid)),
                        Action::new(ActionType::EndGame, None, vec![], Some(pid)),
                    ],
                    ZanStage::Play => self.zan_act_actions(pid),
                }
            }
        }
    }

    /// 打牌の候補（華牌は切れない）。種類ごとに1つ（ツモ牌と同じ種類なら、ツモ牌）。
    fn discard_candidates(&self, pid: u8, exclude_kind: Option<u8>) -> Vec<u8> {
        let p = &self.players[pid as usize];
        let mut by_kind: HashMap<u8, u8> = HashMap::new();
        for &t in &p.hand {
            if is_flower(t) || Some(kind_of(t)) == exclude_kind {
                continue;
            }
            let e = by_kind.entry(kind_of(t)).or_insert(t);
            if self.drawn_tile == Some(t) || (self.drawn_tile != Some(*e) && t < *e) {
                *e = t;
            }
        }
        let mut v: Vec<u8> = by_kind.into_values().collect();
        v.sort();
        v
    }

    /// オープンリーチの人のアガリ牌を除く。すべてがアガリ牌なら（手詰まり）、除かない。
    fn restrict_open_waits(&self, pid: u8, cands: Vec<u8>) -> (Vec<u8>, bool) {
        let ow = self.open_riichi_waits_against(pid);
        if ow.is_empty() {
            return (cands, false);
        }
        let kept: Vec<u8> = cands
            .iter()
            .copied()
            .filter(|&t| !ow.contains(&kind_of(t)))
            .collect();
        if kept.is_empty() && !cands.is_empty() {
            (cands, true)
        } else {
            (kept, false)
        }
    }

    /// リーチの宣言牌にできる牌（`open` ならオープンリーチ。フリテンでもできる）。
    fn riichi_discards(&self, pid: u8, open: bool) -> Vec<u8> {
        let p = &self.players[pid as usize];
        let mut out = Vec::new();
        for t in self.discard_candidates(pid, None) {
            let w = self.waits_after_discard(pid, t);
            if w.is_empty() {
                continue;
            }
            if !open {
                let furiten =
                    w.contains(&kind_of(t)) || p.discards.iter().any(|&d| w.contains(&kind_of(d)));
                if furiten {
                    continue;
                }
            }
            out.push(t);
        }
        out
    }

    /// リーチの宣言牌として選べる牌。ふつうの打牌が手詰まりでなければ、オープンリーチの人の待ちの牌は
    /// 宣言牌にできない（リーチを選ぶことで手詰まりに入れない。監査の指摘）。
    pub fn allowed_riichi_discards(&self, pid: u8, open: bool) -> Vec<u8> {
        let cands = self.riichi_discards(pid, open);
        let (_, normal_tezumari) =
            self.restrict_open_waits(pid, self.discard_candidates(pid, None));
        if normal_tezumari {
            return cands;
        }
        let ow = self.open_riichi_waits_against(pid);
        cands
            .into_iter()
            .filter(|&t| !ow.contains(&kind_of(t)))
            .collect()
    }

    /// ポンの直後の打牌の候補（食い換えを禁じる設定なら、ポンした種類を除く。除くと何も残らなければ、除かない）。
    pub fn after_pon_candidates(&self, pid: u8) -> Vec<u8> {
        let k = self.zan.after_pon.filter(|_| self.sanma.kuikae_forbidden);
        let cands = self.discard_candidates(pid, k);
        if cands.is_empty() {
            self.discard_candidates(pid, None)
        } else {
            cands
        }
    }

    fn discard_actions(&self, pid: u8, tiles: &[u8]) -> Vec<Action> {
        tiles
            .iter()
            .map(|&t| Action::new(ActionType::Discard, Some(t), vec![], Some(pid)))
            .collect()
    }

    fn zan_act_actions(&self, pid: u8) -> Vec<Action> {
        let p = &self.players[pid as usize];
        let mut out = Vec::new();

        // リーチの宣言の後の打牌
        if p.riichi_stage {
            let tiles = self.allowed_riichi_discards(pid, self.zan.declaring_open);
            return self.discard_actions(pid, &tiles);
        }

        // ポンの直後：打牌だけ（食い換えはできない）
        if self.zan.after_pon.is_some() {
            let (tiles, _) = self.restrict_open_waits(pid, self.after_pon_candidates(pid));
            return self.discard_actions(pid, &tiles);
        }

        let Some(drawn) = self.drawn_tile else {
            return out;
        };

        // リーチの後
        if p.riichi_declared {
            if is_flower(drawn) {
                return vec![Action::new(
                    ActionType::Kita,
                    Some(drawn),
                    vec![],
                    Some(pid),
                )];
            }
            if self.sanma.shiro_pocchi && drawn == SHIRO_POCCHI {
                return vec![Action::new(ActionType::Tsumo, None, vec![], Some(pid))];
            }
            let h = self.hand_without(pid, drawn);
            if self.tsumo_eval(pid, drawn, &h).is_win {
                return vec![Action::new(ActionType::Tsumo, None, vec![], Some(pid))];
            }
            out.push(Action::new(
                ActionType::Discard,
                Some(drawn),
                vec![],
                Some(pid),
            ));
            // ツモってきた牌の暗槓：カンの前と後で、待ちの牌の種類が同じ
            let k = kind_of(drawn);
            let quad: Vec<u8> = p
                .hand
                .iter()
                .copied()
                .filter(|&t| kind_of(t) == k)
                .collect();
            if quad.len() == 4 && self.kan_possible() {
                let before = zan_eval::waits(&h, &p.melds, &self.sanma);
                let rest: Vec<u8> = p
                    .hand
                    .iter()
                    .copied()
                    .filter(|&t| kind_of(t) != k)
                    .collect();
                let mut melds = p.melds.clone();
                melds.push(Meld::new(MeldType::Ankan, quad.clone(), false, -1, None));
                let after = zan_eval::waits(&rest, &melds, &self.sanma);
                if before == after && !self.ankan_blocked_by_open(pid, drawn) {
                    out.push(Action::new(ActionType::Ankan, Some(drawn), quad, Some(pid)));
                }
            }
            return out;
        }

        // ふつうの切り番
        let h = self.hand_without(pid, drawn);
        if self.tsumo_eval(pid, drawn, &h).is_win {
            out.push(Action::new(ActionType::Tsumo, None, vec![], Some(pid)));
        }
        if let Some(&f) = p.hand.iter().filter(|&&t| is_flower(t)).min() {
            out.push(Action::new(ActionType::Kita, Some(f), vec![], Some(pid)));
        }
        // 海底牌をツモった人（ツモれる山が0枚）は、リーチできない
        let can_riichi = self.is_menzen(pid) && self.wall.drawable_count > 0 && p.score >= 1000;
        if can_riichi {
            if !self.allowed_riichi_discards(pid, false).is_empty() {
                out.push(Action::new(ActionType::Riichi, None, vec![], Some(pid)));
            }
            if self.sanma.open_riichi && !self.allowed_riichi_discards(pid, true).is_empty() {
                out.push(Action::new(ActionType::OpenRiichi, None, vec![], Some(pid)));
            }
        }
        if self.kan_possible() {
            let mut counts: HashMap<u8, Vec<u8>> = HashMap::new();
            for &t in &p.hand {
                if !is_flower(t) {
                    counts.entry(kind_of(t)).or_default().push(t);
                }
            }
            let mut kinds: Vec<u8> = counts.keys().copied().collect();
            kinds.sort();
            for k in kinds {
                let tiles = &counts[&k];
                if tiles.len() == 4 && !self.ankan_blocked_by_open(pid, tiles[0]) {
                    out.push(Action::new(
                        ActionType::Ankan,
                        Some(tiles[0]),
                        tiles.clone(),
                        Some(pid),
                    ));
                }
            }
            for m in &p.melds {
                if m.meld_type != MeldType::Pon {
                    continue;
                }
                let k = kind_of(m.tiles[0]);
                if let Some(&t) = p.hand.iter().find(|&&t| kind_of(t) == k) {
                    let blocked = self.open_riichi_waits_against(pid).contains(&k);
                    if !blocked {
                        out.push(Action::new(
                            ActionType::Kakan,
                            Some(t),
                            m.tiles.clone(),
                            Some(pid),
                        ));
                    }
                }
            }
        }
        let (tiles, _) = self.restrict_open_waits(pid, self.discard_candidates(pid, None));
        out.extend(self.discard_actions(pid, &tiles));
        out
    }

    /// オープンリーチの人が、この牌の暗槓で国士無双のロンができるなら、その暗槓は選べない（読み）。
    fn ankan_blocked_by_open(&self, pid: u8, tile: u8) -> bool {
        (0..NP as u8).any(|q| {
            q != pid
                && self.zan.open_riichi[q as usize]
                && self.ron_eval(q, tile, RonKind::AnkanKokushi).is_some()
        })
    }

    /// 対局AIの入力：アガリの行動（ツモ・ロン・白ポッチのアガリ牌）の、そのアガリの判定。アガる時点で決まる役は含める。
    /// 裏ドラは、白ポッチの場面（表示牌が見えている）だけ数え、それ以外は数えない。
    pub fn zan_win_value(&self, pid: u8, act: &Action) -> Option<ZanWin> {
        let mut s = self.clone();
        let pocchi = matches!(self.zan.stage, ZanStage::Pocchi { .. });
        s.zan.hide_ura = !pocchi;
        match act.action_type {
            ActionType::Tsumo => {
                let drawn = self.drawn_tile?;
                let h = self.hand_without(pid, drawn);
                Some(s.tsumo_eval(pid, drawn, &h))
            }
            ActionType::PocchiWin => {
                let h = self.hand_without(pid, SHIRO_POCCHI);
                Some(s.tsumo_eval(pid, act.tile?, &h))
            }
            ActionType::Ron => {
                let tile = act.tile?;
                let kind = match &self.pending_kan {
                    Some((_, a)) if a.action_type == ActionType::Kakan => RonKind::Chankan,
                    Some(_) => RonKind::AnkanKokushi,
                    None => RonKind::Discard,
                };
                s.ron_eval(pid, tile, kind)
            }
            _ => None,
        }
    }

    /// 席 `q` が `consumed` の2枚でポンしたとしたときの、直後の打牌の候補（種類ごとに1枚。食い換えと、オープンリーチの
    /// 人の待ちの牌の制限を含む。after_pon_candidates と restrict_open_waits と同じ規則）。対局AIの候補を作るのに使う。
    pub fn pon_discard_candidates(&self, q: u8, consumed: &[u8], kind: u8) -> Vec<u8> {
        let mut hand = self.players[q as usize].hand.clone();
        for c in consumed {
            if let Some(i) = hand.iter().position(|x| x == c) {
                hand.remove(i);
            }
        }
        let pick = |exclude: Option<u8>| -> Vec<u8> {
            let mut by_kind: HashMap<u8, u8> = HashMap::new();
            for &t in &hand {
                if is_flower(t) || Some(kind_of(t)) == exclude {
                    continue;
                }
                let e = by_kind.entry(kind_of(t)).or_insert(t);
                if t < *e {
                    *e = t;
                }
            }
            let mut v: Vec<u8> = by_kind.into_values().collect();
            v.sort();
            v
        };
        let mut cands = pick(Some(kind).filter(|_| self.sanma.kuikae_forbidden));
        if cands.is_empty() {
            cands = pick(None);
        }
        // ポンが成立すると、宣言中のオープンリーチも同時に成立するので、その待ちも数える。
        let ow = self.open_riichi_waits_with(q, true);
        let kept: Vec<u8> = cands
            .iter()
            .copied()
            .filter(|&t| !ow.contains(&kind_of(t)))
            .collect();
        if kept.is_empty() { cands } else { kept }
    }

    /// ポンすると、直後の打牌が手詰まり（切れる牌がすべてオープンリーチの人の待ちの牌）になるか。そのポンは
    /// 選べない（自分から手詰まりに入れない。監査の指摘。ルール表11章・13章の手詰まりの読み）。
    /// ポンの後に華牌でない牌が1枚も残らないときも、切れる牌がないので、そのポンは選べない（監査の指摘）。
    fn pon_forces_tezumari(&self, q: u8, consumed: &[u8], kind: u8) -> bool {
        let ow = self.open_riichi_waits_with(q, true);
        let mut hand = self.players[q as usize].hand.clone();
        for c in consumed {
            if let Some(i) = hand.iter().position(|x| x == c) {
                hand.remove(i);
            }
        }
        let cands: Vec<u8> = hand
            .iter()
            .copied()
            .filter(|&t| !(is_flower(t) || self.sanma.kuikae_forbidden && kind_of(t) == kind))
            .collect();
        if hand.iter().all(|&t| is_flower(t)) {
            return true;
        }
        // 食い換えの牌しか残らないときは、ポンの直後の候補（after_pon_candidates）と同じく、それを切る候補にする。
        let cands: Vec<u8> = if cands.is_empty() {
            hand.iter().copied().filter(|&t| !is_flower(t)).collect()
        } else {
            cands
        };
        !ow.is_empty() && !cands.is_empty() && cands.iter().all(|&t| ow.contains(&kind_of(t)))
    }

    /// 他家の牌に応える行動（ロン・ポン・明槓・見送り）。リーチしていてロンできる人は、ロンだけ。
    fn response_actions(&self, q: u8, tile: u8, kind: RonKind) -> Vec<Action> {
        let mut out = Vec::new();
        let can_ron = self.ron_eval(q, tile, kind).is_some();
        if can_ron {
            out.push(Action::new(ActionType::Ron, Some(tile), vec![], Some(q)));
            if self.players[q as usize].riichi_declared {
                return out;
            }
        }
        if kind == RonKind::Discard
            && !self.zan.houtei_discard
            && !self.players[q as usize].riichi_declared
        {
            let k = kind_of(tile);
            let same: Vec<u8> = self.players[q as usize]
                .hand
                .iter()
                .copied()
                .filter(|&t| kind_of(t) == k)
                .collect();
            if same.len() >= 2 && !self.pon_forces_tezumari(q, &same[..2], k) {
                out.push(Action::new(
                    ActionType::Pon,
                    Some(tile),
                    same[..2].to_vec(),
                    Some(q),
                ));
            }
            if same.len() == 3 && self.kan_possible() {
                out.push(Action::new(
                    ActionType::Daiminkan,
                    Some(tile),
                    same.clone(),
                    Some(q),
                ));
            }
        }
        if !out.is_empty() {
            out.push(Action::new(ActionType::Pass, None, vec![], Some(q)));
        }
        out
    }

    // ------------------------------------------------------------------
    // 進める
    // ------------------------------------------------------------------

    /// ザンルールの `step`。選べる行動のある席は、全員が行動を渡す。足りない・選べない行動は、エラー
    /// （`last_error`）で、状態を変えない。
    pub fn zan_step(&mut self, actions: &HashMap<u8, Action>) {
        if self.is_done {
            return;
        }
        self.last_error = None;
        let mut chosen: HashMap<u8, Action> = HashMap::new();
        for pid in 0..NP as u8 {
            let legals = self.zan_legal_actions(pid);
            match (legals.is_empty(), actions.get(&pid)) {
                (true, None) => {}
                (true, Some(_)) => {
                    return self.zan_fail(format!("席{}は、いま行動できない", pid));
                }
                (false, None) => {
                    return self.zan_fail(format!("席{}の行動がない", pid));
                }
                (false, Some(a)) => {
                    let found = legals
                        .iter()
                        .find(|l| same_action(l, a))
                        .cloned()
                        .or_else(|| {
                            // 打牌は、同じ種類の手牌の牌なら、どの1枚でもよい。華牌を抜くのも、手のどの華牌でもよい。
                            let t = a.tile?;
                            let in_hand = self.players[pid as usize].hand.contains(&t);
                            if a.action_type == ActionType::Kita {
                                let ok = in_hand
                                    && is_flower(t)
                                    && legals.iter().any(|l| l.action_type == ActionType::Kita);
                                return ok.then(|| {
                                    Action::new(ActionType::Kita, Some(t), vec![], Some(pid))
                                });
                            }
                            if a.action_type != ActionType::Discard {
                                return None;
                            }
                            legals
                                .iter()
                                .find(|l| {
                                    l.action_type == ActionType::Discard
                                        && l.tile.map(kind_of) == Some(kind_of(t))
                                })
                                .filter(|_| in_hand)
                                .map(|_| {
                                    Action::new(ActionType::Discard, Some(t), vec![], Some(pid))
                                })
                        });
                    match found {
                        Some(l) => {
                            chosen.insert(pid, l);
                        }
                        None => {
                            return self
                                .zan_fail(format!("席{}の行動は、選べる行動にない：{:?}", pid, a));
                        }
                    }
                }
            }
        }
        match self.phase {
            Phase::WaitAct => {
                let pid = self.current_player;
                let Some(a) = chosen.remove(&pid) else {
                    return self.zan_fail("行動する席がない".into());
                };
                self.zan_act(pid, a);
            }
            Phase::WaitResponse => self.zan_respond(chosen),
        }
    }

    fn zan_act(&mut self, pid: u8, a: Action) {
        match self.zan.stage.clone() {
            ZanStage::Pocchi { .. } => {
                let tile = a.tile.expect("PocchiWin has a tile");
                self.zan_pocchi_win(pid, tile);
            }
            ZanStage::Declare => {
                let t = a.action_type == ActionType::DeclareTenpai;
                self.zan.declared[pid as usize] = Some(t);
                self.zan_log(vec![
                    (
                        "type",
                        Value::String(if t { "tenpai" } else { "noten" }.into()),
                    ),
                    ("actor", Value::Number(pid.into())),
                ]);
                self.zan_continue_declare();
            }
            ZanStage::AllLast => {
                if a.action_type == ActionType::ContinueGame {
                    self.zan.stage = ZanStage::Play;
                    let h = self.zan.pending_honba;
                    self.zan_next_round(true, h);
                } else {
                    self.zan_end_game();
                }
            }
            ZanStage::Play => match a.action_type {
                ActionType::Tsumo => self.zan_tsumo(pid),
                ActionType::Kita => self.zan_kita(pid, a.tile.expect("Kita has a tile")),
                ActionType::Riichi | ActionType::OpenRiichi => {
                    let open = a.action_type == ActionType::OpenRiichi;
                    self.players[pid as usize].riichi_stage = true;
                    self.zan.declaring_open = open;
                    self.zan_log(vec![
                        ("type", Value::String("reach".into())),
                        ("actor", Value::Number(pid.into())),
                    ]);
                }
                ActionType::Ankan => self.zan_ankan(pid, a),
                ActionType::Kakan => self.zan_kakan(pid, a),
                ActionType::Discard => self.zan_discard(pid, a.tile.expect("Discard has a tile")),
                _ => self.zan_fail(format!("行動 {:?} は、この場面にない", a.action_type)),
            },
        }
    }

    /// 山からツモる（次の人の番）。ツモれる山がなければ流局。
    fn zan_draw(&mut self, pid: u8) {
        if self.wall.drawable_count == 0 {
            return self.zan_exhaustive_draw();
        }
        let Some(t) = self.wall.tiles.pop() else {
            return self.zan_stop("山に牌がない".into());
        };
        self.wall.drawable_count -= 1;
        self.current_player = pid;
        self.players[pid as usize].hand.push(t);
        self.drawn_tile = Some(t);
        self.zan.draw_rinshan = false;
        self.zan.draw_haitei = self.wall.drawable_count == 0;
        self.zan.after_pon = None;
        self.zan.same_turn_furiten[pid as usize] = false;
        self.zan.has_drawn[pid as usize] = true;
        self.zan.genbutsu_temp[pid as usize] = 0;
        self.needs_tsumo = false;
        self.phase = Phase::WaitAct;
        self.active_players = vec![pid];
        self.zan_log_tsumo(pid, t);
    }

    fn zan_log_tsumo(&mut self, pid: u8, t: u8) {
        let s = self.zan_mjai(t);
        self.zan_log(vec![
            ("type", Value::String("tsumo".into())),
            ("actor", Value::Number(pid.into())),
            ("pai", Value::String(s)),
        ]);
    }

    /// 補充の牌を引く。`rinshan` ならカンの補充（嶺上）。華牌の補充は、もとの牌の扱いを引き継ぐ。
    fn zan_replacement(&mut self, pid: u8, rinshan: bool) {
        let Some(t) = self.wall.draw_replacement() else {
            return self.zan_stop("補充の牌がない".into());
        };
        self.players[pid as usize].hand.push(t);
        self.drawn_tile = Some(t);
        if rinshan {
            self.zan.draw_rinshan = true;
            self.zan.draw_haitei = false;
            self.zan.same_turn_furiten[pid as usize] = false;
        }
        self.current_player = pid;
        self.phase = Phase::WaitAct;
        self.active_players = vec![pid];
        self.zan_log_tsumo(pid, t);
    }

    fn zan_kita(&mut self, pid: u8, tile: u8) {
        let p = &mut self.players[pid as usize];
        if let Some(i) = p.hand.iter().position(|&x| x == tile) {
            p.hand.remove(i);
        }
        p.kita_tiles.push(tile);
        // 華牌は空気：一発・第一巡・流しに影響しない
        let s = self.zan_mjai(tile);
        self.zan_log(vec![
            ("type", Value::String("kita".into())),
            ("actor", Value::Number(pid.into())),
            ("pai", Value::String(s)),
        ]);
        self.zan_replacement(pid, false);
    }

    fn zan_tsumo(&mut self, pid: u8) {
        let drawn = self.drawn_tile.expect("tsumo after a draw");
        let p = &self.players[pid as usize];
        if p.riichi_declared && self.sanma.shiro_pocchi && drawn == SHIRO_POCCHI {
            let h = self.hand_without(pid, drawn);
            let waits = zan_eval::waits(&h, &p.melds, &self.sanma);
            // 裏ドラ表示牌を見せてから選ぶ
            let ura: Vec<Value> = self
                .ura_indicators()
                .iter()
                .map(|&t| Value::String(self.zan_mjai(t)))
                .collect();
            self.zan_log(vec![
                ("type", Value::String("ura_reveal".into())),
                ("actor", Value::Number(pid.into())),
                ("ura_markers", Value::Array(ura)),
            ]);
            if waits.len() == 1 {
                return self.zan_pocchi_win(pid, waits[0] * 4);
            }
            self.zan.ura_shown = self.ura_indicators();
            self.zan.stage = ZanStage::Pocchi { waits };
            return;
        }
        let h = self.hand_without(pid, drawn);
        let r = self.tsumo_eval(pid, drawn, &h);
        self.zan_settle_wins(vec![(pid, r, false, drawn)], None, false);
    }

    fn zan_pocchi_win(&mut self, pid: u8, tile: u8) {
        self.zan.stage = ZanStage::Play;
        self.zan.ura_shown.clear();
        let h = self.hand_without(pid, SHIRO_POCCHI);
        let r = self.tsumo_eval(pid, tile, &h);
        if !r.is_win {
            return self.zan_stop(format!("白ポッチで選んだ牌 {} でアガリにならない", tile));
        }
        self.zan_settle_wins(vec![(pid, r, false, tile)], None, true);
    }

    fn zan_discard(&mut self, pid: u8, tile: u8) {
        // 手詰まりの打牌か（打つ前の手で確かめる）
        let declaring = self.players[pid as usize].riichi_stage;
        let in_riichi = self.players[pid as usize].riichi_declared;
        // 手詰まり：切れる牌（リーチの宣言中も、ふつうの打牌の候補で数える。ポンの直後は、食い換えを除いた候補）が、
        // すべてオープンリーチの人の待ちの牌。
        let tezumari = !in_riichi && {
            let cands = if self.zan.after_pon.is_some() {
                self.after_pon_candidates(pid)
            } else {
                self.discard_candidates(pid, None)
            };
            self.restrict_open_waits(pid, cands).1
        };
        let first_discard = self.players[pid as usize].discards.is_empty();
        let tsumogiri = self.drawn_tile == Some(tile);
        {
            let p = &mut self.players[pid as usize];
            if let Some(i) = p.hand.iter().position(|&x| x == tile) {
                p.hand.remove(i);
            }
            p.discards.push(tile);
            p.discard_from_hand.push(!tsumogiri);
            p.discard_is_riichi.push(declaring);
            p.nagashi_eligible &= is_yaochuu_kind(kind_of(tile));
            if declaring {
                p.riichi_stage = false;
                p.riichi_declaration_index = Some(p.discards.len() - 1);
                p.double_riichi_declared = first_discard && !self.zan.calls_happened;
            } else if in_riichi {
                p.ippatsu_cycle = false;
            }
        }
        if declaring {
            self.riichi_pending_acceptance = Some(pid);
            self.riichi_sutehais[pid as usize] = Some(tile);
        }
        if !tsumogiri {
            self.last_tedashis[pid as usize] = Some(tile);
        }
        self.zan_record_discard(pid, tile, tsumogiri, declaring);
        self.zan.tezumari_discard = tezumari;
        self.zan.houtei_discard = self.wall.drawable_count == 0;
        self.zan.after_pon = None;
        self.zan.draw_rinshan = false;
        self.zan.draw_haitei = false;
        self.drawn_tile = None;
        self.last_discard = Some((pid, tile));
        let s = self.zan_mjai(tile);
        self.zan_log(vec![
            ("type", Value::String("dahai".into())),
            ("actor", Value::Number(pid.into())),
            ("pai", Value::String(s)),
            ("tsumogiri", Value::Bool(tsumogiri)),
        ]);
        self.zan_open_responses(pid, tile, RonKind::Discard);
    }

    /// 全員に見えている牌の枚数（34種類）：捨て牌（鳴かれた牌は副露の側で数える）、副露、ドラ表示牌、
    /// オープンリーチで見せている手牌。
    pub fn zan_visible_all(&self) -> [u8; TILE_MAX] {
        let mut seen = [0u8; TILE_MAX];
        let mut add = |t: u8| {
            if (t as usize) < TILE_MAX * 4 {
                seen[(t / 4) as usize] += 1;
            }
        };
        for d in &self.zan.river {
            if !d.called {
                add(d.tile);
            }
        }
        for p in &self.players {
            for m in &p.melds {
                for &t in &m.tiles {
                    add(t);
                }
            }
        }
        for &t in &self.wall.dora_indicators {
            add(t);
        }
        for (i, p) in self.players.iter().enumerate() {
            if self.zan.open_riichi[i] {
                for &t in &p.hand {
                    add(t);
                }
            }
        }
        seen
    }

    /// 席 `seat` に対する現物（34種類）。
    pub fn zan_genbutsu(&self, seat: usize) -> [bool; TILE_MAX] {
        let bits = self.zan.genbutsu_keep[seat] | self.zan.genbutsu_temp[seat];
        std::array::from_fn(|k| bits >> k & 1 == 1)
    }

    /// 打牌を記録する。危険度は、切られる直前に全員に見えていた牌と、その時点の現物で数える。そのあと、現物を更新する。
    fn zan_record_discard(&mut self, pid: u8, tile: u8, tsumogiri: bool, declaring: bool) {
        let n = crate::zan_ai::danger::unseen(&self.zan_visible_all());
        let k = (tile / 4) as usize;
        let mut danger = [[0u8; 5]; NP];
        for (t, d) in danger.iter_mut().enumerate() {
            if t != pid as usize && k < TILE_MAX {
                let g = self.zan_genbutsu(t);
                // オープンリーチの席には、見えている待ちで決める（設計書 3.7）。
                *d = if self.zan.open_riichi[t] && self.players[t].riichi_declared {
                    let p = &self.players[t];
                    let w = zan_eval::waits(&p.hand, &p.melds, &self.sanma);
                    crate::zan_ai::danger::open_riichi_combos(&p.hand, &p.melds, &w, &g)[k]
                } else {
                    crate::zan_ai::danger::combo_counts(&n, &g)[k]
                };
            }
        }
        self.zan.river.push(ZanDiscard {
            seat: pid,
            tile,
            order: self.zan.river.len() as u16,
            tsumogiri,
            riichi_declaration: declaring,
            called: false,
            danger,
        });
        if k < TILE_MAX {
            self.zan.genbutsu_keep[pid as usize] |= 1 << k;
            // ほかの席にとっての「通った牌」は、だれもロンしなかったと決まってから加える（zan_mark_passed）。
            self.zan.pending_pass = Some((pid, k as u8));
        }
    }

    /// 打牌が通った（だれもロンしなかった）：ほかの席の現物に加える。
    fn zan_mark_passed(&mut self) {
        let Some((pid, k)) = self.zan.pending_pass.take() else {
            return;
        };
        for t in 0..NP {
            if t == pid as usize {
                continue;
            }
            if self.players[t].riichi_declared {
                self.zan.genbutsu_keep[t] |= 1 << k;
            }
            self.zan.genbutsu_temp[t] |= 1 << k;
        }
    }

    /// 他家の応える場面に入る。誰も応えられなければ、そのまま進む。
    fn zan_open_responses(&mut self, from: u8, tile: u8, kind: RonKind) {
        let mut claims = HashMap::new();
        let mut active = Vec::new();
        for i in 1..NP as u8 {
            let q = (from + i) % NP as u8;
            let acts = self.response_actions(q, tile, kind);
            if !acts.is_empty() {
                claims.insert(q, acts);
                active.push(q);
            }
        }
        if active.is_empty() {
            return self.zan_after_responses(from, kind);
        }
        self.current_claims = claims;
        self.active_players = active;
        self.phase = Phase::WaitResponse;
    }

    fn zan_respond(&mut self, chosen: HashMap<u8, Action>) {
        let (from, tile) = match &self.pending_kan {
            Some((p, a)) => (*p, a.tile.expect("kan has a tile")),
            None => self.last_discard.expect("a discard to respond to"),
        };
        let kind = match &self.pending_kan {
            Some((_, a)) if a.action_type == ActionType::Kakan => RonKind::Chankan,
            Some(_) => RonKind::AnkanKokushi,
            None => RonKind::Discard,
        };
        let claims = std::mem::take(&mut self.current_claims);
        let mut rons = Vec::new();
        let mut call: Option<Action> = None;
        for i in 1..NP as u8 {
            let q = (from + i) % NP as u8;
            let Some(a) = chosen.get(&q) else { continue };
            let could_ron = claims
                .get(&q)
                .is_some_and(|v| v.iter().any(|x| x.action_type == ActionType::Ron));
            match a.action_type {
                ActionType::Ron => rons.push(q),
                ActionType::Pon | ActionType::Daiminkan => {
                    if could_ron {
                        self.zan.same_turn_furiten[q as usize] = true;
                    }
                    call = Some(a.clone());
                }
                _ => {
                    if could_ron {
                        self.zan.same_turn_furiten[q as usize] = true;
                    }
                }
            }
        }
        self.active_players.clear();
        if !rons.is_empty() {
            let wins: Vec<(u8, ZanWin, bool, u8)> = rons
                .iter()
                .map(|&q| {
                    let r = self.ron_eval(q, tile, kind).expect("a legal ron");
                    let tez = kind == RonKind::Discard
                        && self.zan.tezumari_discard
                        && self.zan.open_riichi[q as usize];
                    (q, r, tez, tile)
                })
                .collect();
            self.pending_kan = None;
            return self.zan_settle_wins(wins, Some(from), false);
        }
        if let Some((p, a)) = self.pending_kan.take() {
            if a.action_type == ActionType::Kakan {
                return self.zan_establish_kan(p);
            }
            // 暗槓（表示牌はめくってある）：補充の牌を引く
            return self.zan_replacement(p, true);
        }
        if let Some(a) = call {
            return self.zan_call(a, from, tile);
        }
        self.zan_after_responses(from, kind);
    }

    /// 誰も応えなかった：リーチの成立、次のツモか流局。カンの場合は、カンを進める。
    fn zan_after_responses(&mut self, from: u8, kind: RonKind) {
        match kind {
            RonKind::Chankan => {
                self.pending_kan = None;
                self.zan_establish_kan(from)
            }
            RonKind::AnkanKokushi => {
                self.pending_kan = None;
                self.zan_replacement(from, true)
            }
            RonKind::Discard => {
                self.zan_mark_passed();
                self.zan_accept_riichi();
                if self.zan.houtei_discard {
                    return self.zan_exhaustive_draw();
                }
                let next = (from + 1) % NP as u8;
                self.zan_draw(next);
            }
        }
    }

    fn zan_accept_riichi(&mut self) {
        let Some(p) = self.riichi_pending_acceptance.take() else {
            return;
        };
        let pl = &mut self.players[p as usize];
        pl.score -= 1000;
        pl.score_delta -= 1000;
        pl.riichi_declared = true;
        pl.ippatsu_cycle = true;
        self.riichi_sticks += 1;
        let open = self.zan.declaring_open;
        self.zan.open_riichi[p as usize] = open;
        self.zan.declaring_open = false;
        self.zan_log(vec![
            ("type", Value::String("reach_accepted".into())),
            ("actor", Value::Number(p.into())),
        ]);
        if open {
            let hand: Vec<Value> = {
                let mut h = self.players[p as usize].hand.clone();
                h.sort();
                h.iter().map(|&t| Value::String(self.zan_mjai(t))).collect()
            };
            self.zan_log(vec![
                ("type", Value::String("open_reach".into())),
                ("actor", Value::Number(p.into())),
                ("tehai", Value::Array(hand)),
            ]);
        }
    }

    fn zan_clear_ippatsu(&mut self) {
        for p in &mut self.players {
            p.ippatsu_cycle = false;
        }
    }

    fn zan_call(&mut self, a: Action, from: u8, tile: u8) {
        self.zan_mark_passed();
        self.zan_accept_riichi();
        let q = a.actor.expect("call has an actor");
        let p = &mut self.players[q as usize];
        for &t in &a.consume_tiles {
            if let Some(i) = p.hand.iter().position(|&x| x == t) {
                p.hand.remove(i);
            }
        }
        let mut tiles = a.consume_tiles.clone();
        tiles.push(tile);
        tiles.sort();
        let mt = if a.action_type == ActionType::Pon {
            MeldType::Pon
        } else {
            MeldType::Daiminkan
        };
        p.melds
            .push(Meld::new(mt, tiles, true, from as i8, Some(tile)));
        self.players[from as usize].nagashi_eligible = false;
        self.zan.calls_happened = true;
        self.zan.same_turn_furiten[q as usize] = false; // 取牌（読み：ポンも取牌）
        self.zan.genbutsu_temp[q as usize] = 0;
        if let Some(last) = self.zan.river.last_mut() {
            last.called = true;
        }
        self.zan_clear_ippatsu();
        let cons: Vec<Value> = a
            .consume_tiles
            .iter()
            .map(|&t| Value::String(self.zan_mjai(t)))
            .collect();
        let ts = self.zan_mjai(tile);
        self.zan_log(vec![
            (
                "type",
                Value::String(
                    if mt == MeldType::Pon {
                        "pon"
                    } else {
                        "daiminkan"
                    }
                    .into(),
                ),
            ),
            ("actor", Value::Number(q.into())),
            ("target", Value::Number(from.into())),
            ("pai", Value::String(ts)),
            ("consumed", Value::Array(cons)),
        ]);
        self.current_player = q;
        self.drawn_tile = None;
        if mt == MeldType::Pon {
            self.zan.after_pon = Some(kind_of(tile));
            self.phase = Phase::WaitAct;
            self.active_players = vec![q];
        } else {
            self.zan.after_pon = None;
            self.zan.kan_count += 1;
            self.zan_flip_kan_indicator();
            self.zan_replacement(q, true);
        }
    }

    /// カンの表示牌をすぐにめくる（ツモれる山が2枚減る）。
    fn zan_flip_kan_indicator(&mut self) {
        if let Some(t) = self.wall.take_kan_indicator_stack() {
            let s = self.zan_mjai(t);
            self.zan_log(vec![
                ("type", Value::String("dora".into())),
                ("dora_marker", Value::String(s)),
            ]);
        }
    }

    fn zan_ankan(&mut self, pid: u8, a: Action) {
        let p = &mut self.players[pid as usize];
        for &t in &a.consume_tiles {
            if let Some(i) = p.hand.iter().position(|&x| x == t) {
                p.hand.remove(i);
            }
        }
        p.melds.push(Meld::new(
            MeldType::Ankan,
            a.consume_tiles.clone(),
            false,
            -1,
            None,
        ));
        p.nagashi_eligible = false; // 暗副露も副露（流しの条件）
        self.zan.calls_happened = true;
        self.zan.kan_count += 1;
        self.zan_clear_ippatsu();
        self.drawn_tile = None;
        let cons: Vec<Value> = a
            .consume_tiles
            .iter()
            .map(|&t| Value::String(self.zan_mjai(t)))
            .collect();
        self.zan_log(vec![
            ("type", Value::String("ankan".into())),
            ("actor", Value::Number(pid.into())),
            ("consumed", Value::Array(cons)),
        ]);
        // カンの牌を見せた時点で、表示牌をめくる。その後で、国士無双のロンを確かめる。
        self.zan_flip_kan_indicator();
        let tile = a.consume_tiles[0];
        self.pending_kan = Some((pid, a));
        self.zan_open_responses(pid, tile, RonKind::AnkanKokushi);
    }

    fn zan_kakan(&mut self, pid: u8, a: Action) {
        let tile = a.tile.expect("Kakan has a tile");
        let k = kind_of(tile);
        let p = &mut self.players[pid as usize];
        if let Some(i) = p.hand.iter().position(|&x| x == tile) {
            p.hand.remove(i);
        }
        if let Some(m) = p
            .melds
            .iter_mut()
            .find(|m| m.meld_type == MeldType::Pon && kind_of(m.tiles[0]) == k)
        {
            m.meld_type = MeldType::Kakan;
            m.tiles.push(tile);
            m.tiles.sort();
        }
        self.drawn_tile = None;
        let ts = self.zan_mjai(tile);
        self.zan_log(vec![
            ("type", Value::String("kakan".into())),
            ("actor", Value::Number(pid.into())),
            ("pai", Value::String(ts)),
        ]);
        // 搶槓のロンを先に確かめる。ロンがあれば、カンは成立しない。
        self.pending_kan = Some((pid, a));
        self.zan_open_responses(pid, tile, RonKind::Chankan);
    }

    /// 加槓の成立：回数、一発が消える、表示牌、補充の牌。
    fn zan_establish_kan(&mut self, pid: u8) {
        self.zan.calls_happened = true;
        self.zan.kan_count += 1;
        self.zan_clear_ippatsu();
        self.zan_flip_kan_indicator();
        self.zan_replacement(pid, true);
    }

    // ------------------------------------------------------------------
    // アガリの精算
    // ------------------------------------------------------------------

    /// アガリの精算。`wins` は（アガった人、判定の結果、手詰まり放銃か、アガリ牌）で、放銃者の下家から順。
    fn zan_settle_wins(
        &mut self,
        wins: Vec<(u8, ZanWin, bool, u8)>,
        loser: Option<u8>,
        pocchi: bool,
    ) {
        // 宣言牌へのロン：リーチは成立しない（供託は出さない）
        if loser.is_some() && self.riichi_pending_acceptance == loser {
            self.riichi_pending_acceptance = None;
            self.zan.declaring_open = false;
        }
        let mut renchan = false;
        let head = wins[0].0;
        for (idx, (w, r, tezumari, win_tile)) in wins.iter().enumerate() {
            let w = *w;
            let dealer = w == self.oya;
            let han = if *tezumari { 13 } else { r.han };
            let (ron, ko, oya_pay) = zan_eval::table_points(&self.sanma, han, dealer);
            let mut pts = [0i32; NP];
            match loser {
                Some(l) => {
                    pts[l as usize] -= ron;
                    pts[w as usize] += ron;
                }
                None => {
                    for q in 0..NP as u8 {
                        if q == w {
                            continue;
                        }
                        let pay = if !dealer && q == self.oya {
                            oya_pay
                        } else {
                            ko
                        };
                        pts[q as usize] -= pay;
                        pts[w as usize] += pay;
                    }
                }
            }
            if idx == 0 {
                let honba = self.honba as i32;
                match loser {
                    Some(l) => {
                        let v = honba * self.sanma.honba_ron;
                        pts[l as usize] -= v;
                        pts[w as usize] += v;
                    }
                    None => {
                        for q in 0..NP as u8 {
                            if q != w {
                                let v = honba * self.sanma.honba_tsumo_each;
                                pts[q as usize] -= v;
                                pts[w as usize] += v;
                            }
                        }
                    }
                }
                pts[w as usize] += self.riichi_sticks as i32 * 1000;
                self.riichi_sticks = 0;
            }
            // チップ
            // 役満の手は役の一覧に一発が残らないので、リーチの一発の巡目かどうかで決める（監査の指摘）。
            let ippatsu = r.yaku.iter().any(|&(id, _)| id == ID_IPPATSU)
                || (self.players[w as usize].riichi_declared
                    && self.players[w as usize].ippatsu_cycle);
            let flowers = self.players[w as usize].kita_tiles.len() as u8;
            let tsumo = loser.is_none();
            let unit = (if ippatsu { self.sanma.chip_ippatsu } else { 0 })
                + r.ura as i32 * self.sanma.chip_ura
                + if pocchi { self.sanma.chip_pocchi } else { 0 };
            let mut special = 0;
            if r.yakuman {
                special += if tsumo {
                    self.sanma.chip_yakuman_tsumo_each
                } else {
                    self.sanma.chip_yakuman_ron
                };
            }
            if flowers == 4 {
                special += if tsumo {
                    self.sanma.chip_four_flowers_tsumo_each
                } else {
                    self.sanma.chip_four_flowers_ron
                };
            }
            let per = unit + special;
            let mut chips = [0i32; NP];
            match loser {
                Some(l) => {
                    chips[l as usize] -= per;
                    chips[w as usize] += per;
                }
                None => {
                    for q in 0..NP as u8 {
                        if q != w {
                            chips[q as usize] -= per;
                            chips[w as usize] += per;
                        }
                    }
                }
            }
            for q in 0..NP {
                self.players[q].score += pts[q];
                self.players[q].score_delta += pts[q];
                self.zan.chips[q] += chips[q];
                self.zan.chips_bonus[q] += chips[q];
            }
            self.zan.gainers[w as usize] = true;
            let mut yaku = r.yaku.clone();
            if *tezumari {
                yaku.push((ID_TEZUMARI, 13));
            }
            let rec = ZanWinRecord {
                round: self.zan.rounds_started.saturating_sub(1),
                winner: w,
                loser,
                yaku: yaku.clone(),
                han,
                yakuman: r.yakuman,
                tezumari: *tezumari,
                ippatsu,
                ura: r.ura,
                pocchi,
                flowers,
                points: pts,
                chips,
            };
            self.zan.wins.push(rec);
            let ids: Vec<u32> = yaku.iter().map(|&(id, _)| id).collect();
            self.win_log.push((w, ids.clone(), pts.to_vec()));
            self.win_results.insert(
                w,
                WinResult {
                    is_win: true,
                    yakuman: r.yakuman || *tezumari,
                    ron_agari: ron as u32,
                    tsumo_agari_oya: oya_pay as u32,
                    tsumo_agari_ko: ko as u32,
                    yaku: ids,
                    yaku_han: yaku.iter().map(|&(_, h)| h).collect(),
                    han,
                    fu: 0,
                    pao_payer: None,
                    has_win_shape: true,
                },
            );
            let ura: Vec<Value> = if self.players[w as usize].riichi_declared {
                self.ura_indicators()
                    .iter()
                    .map(|&t| Value::String(self.zan_mjai(t)))
                    .collect()
            } else {
                Vec::new()
            };
            let ts = self.zan_mjai(*win_tile);
            self.zan_log(vec![
                ("type", Value::String("hora".into())),
                ("actor", Value::Number(w.into())),
                ("target", Value::Number(loser.unwrap_or(w).into())),
                ("pai", Value::String(ts)),
                ("ura_markers", Value::Array(ura)),
                ("deltas", serde_json::to_value(pts).expect("valid JSON")),
                ("chips", serde_json::to_value(chips).expect("valid JSON")),
            ]);
            if dealer {
                renchan |= match self.sanma.double_ron_renchan {
                    DoubleRonRenchan::HeadWinner => w == head,
                    DoubleRonRenchan::AnyDealer => true,
                };
            }
        }
        self.last_win_results = self.win_results.clone();
        let next_honba = if renchan {
            self.honba.saturating_add(1)
        } else {
            0
        };
        self.zan_round_over(renchan, next_honba);
    }

    // ------------------------------------------------------------------
    // 流局
    // ------------------------------------------------------------------

    fn zan_exhaustive_draw(&mut self) {
        self.zan_accept_riichi();
        self.zan.nagashi = (0..NP as u8)
            .filter(|&q| {
                let p = &self.players[q as usize];
                p.nagashi_eligible
                    && !p.riichi_declared
                    && p.melds.is_empty()
                    && !p.discards.is_empty()
            })
            .collect();
        if !self.zan.nagashi.is_empty() {
            match self.sanma.nagashi_terms() {
                Err(e) => return self.zan_stop(e),
                Ok(t) => {
                    if self.zan.nagashi.len() == 2 && (t[2] || t[4]) {
                        return self.zan_stop(
                            "決まっていないルールに当たった：2人が同時に流しを成立させたときの、供託と積み棒の受け取り手（docs/sanma_zan_design.md 7.1）".into(),
                        );
                    }
                }
            }
        }
        self.zan.declared = [None; NP];
        for q in 0..NP as u8 {
            let p = &self.players[q as usize];
            if p.riichi_declared {
                self.zan.declared[q as usize] = Some(true);
            } else if self.waits_of(q).is_empty() {
                self.zan.declared[q as usize] = Some(false);
            } else if !self.sanma.declare_tenpai {
                self.zan.declared[q as usize] = Some(true);
            }
        }
        self.drawn_tile = None;
        self.zan_continue_declare();
    }

    /// 東家・南家・西家の順に、宣言を聞く。全員決まったら、精算する。
    fn zan_continue_declare(&mut self) {
        for i in 0..NP as u8 {
            let q = (self.oya + i) % NP as u8;
            if self.zan.declared[q as usize].is_none() {
                self.zan.stage = ZanStage::Declare;
                self.current_player = q;
                self.phase = Phase::WaitAct;
                self.active_players = vec![q];
                return;
            }
        }
        self.zan.stage = ZanStage::Play;
        self.zan_settle_draw();
    }

    fn zan_settle_draw(&mut self) {
        let tenpai: Vec<bool> = self
            .zan
            .declared
            .iter()
            .map(|d| d.unwrap_or(false))
            .collect();
        let nagashi = self.zan.nagashi.clone();
        let terms = if nagashi.is_empty() {
            None
        } else {
            Some(self.sanma.nagashi_terms().expect("checked at the draw"))
        };
        let mut deltas = [0i32; NP];
        // 流し：ツモアガリの役満の点数（項目しだいで、積み棒と供託）
        if let Some(t) = terms {
            for &w in &nagashi {
                let dealer = w == self.oya;
                let (_, ko, oya_pay) = zan_eval::table_points(&self.sanma, 13, dealer);
                let mut pts = [0i32; NP];
                let mut chips = [0i32; NP];
                for q in 0..NP as u8 {
                    if q == w {
                        continue;
                    }
                    let mut pay = if !dealer && q == self.oya {
                        oya_pay
                    } else {
                        ko
                    };
                    if t[4] {
                        pay += self.honba as i32 * self.sanma.honba_tsumo_each;
                    }
                    pts[q as usize] -= pay;
                    pts[w as usize] += pay;
                    chips[q as usize] -= self.sanma.chip_yakuman_tsumo_each;
                    chips[w as usize] += self.sanma.chip_yakuman_tsumo_each;
                }
                if t[2] {
                    pts[w as usize] += self.riichi_sticks as i32 * 1000;
                    self.riichi_sticks = 0;
                }
                for q in 0..NP {
                    deltas[q] += pts[q];
                    self.zan.chips[q] += chips[q];
                    self.zan.chips_bonus[q] += chips[q];
                }
                self.zan.gainers[w as usize] = true;
                self.zan.wins.push(ZanWinRecord {
                    round: self.zan.rounds_started.saturating_sub(1),
                    winner: w,
                    loser: None,
                    yaku: vec![(ID_NAGASHI_YAKUMAN, 13)],
                    han: 13,
                    yakuman: true,
                    flowers: self.players[w as usize].kita_tiles.len() as u8,
                    points: pts,
                    chips,
                    ..Default::default()
                });
                self.win_log
                    .push((w, vec![ID_NAGASHI_YAKUMAN], pts.to_vec()));
            }
        }
        // テンパイ料
        let pay_tenpai = terms.is_none_or(|t| t[3]);
        let n_tenpai = tenpai.iter().filter(|&&t| t).count();
        if pay_tenpai && (n_tenpai == 1 || n_tenpai == 2) {
            let each = self.sanma.noten_pool / 2;
            for n in 0..NP {
                if tenpai[n] {
                    continue;
                }
                for t in 0..NP {
                    if !tenpai[t] {
                        continue;
                    }
                    // テンパイ1人：ノーテン2人が、それぞれ半分。テンパイ2人：ノーテン1人が、それぞれに半分。
                    deltas[n] -= each;
                    deltas[t] += each;
                    self.zan.gainers[t] = true;
                }
            }
        }
        for (p, d) in self.players.iter_mut().zip(deltas) {
            p.score += d;
            p.score_delta += d;
        }
        self.draw_log.push(tenpai.clone());
        let actual: Vec<bool> = (0..NP as u8)
            .map(|q| self.players[q as usize].riichi_declared || !self.waits_of(q).is_empty())
            .collect();
        self.zan.tenpai_actual_log.push(actual);
        self.zan_log(vec![
            ("type", Value::String("ryukyoku".into())),
            (
                "tenpais",
                serde_json::to_value(&tenpai).expect("valid JSON"),
            ),
            (
                "nagashi",
                serde_json::to_value(&nagashi).expect("valid JSON"),
            ),
            ("deltas", serde_json::to_value(deltas).expect("valid JSON")),
        ]);
        let dealer_nagashi = nagashi.contains(&self.oya);
        let renchan = tenpai[self.oya as usize] || (dealer_nagashi && terms.is_some_and(|t| t[0]));
        let next_honba = match terms {
            Some(t) if !t[1] => 0,
            _ => self.honba.saturating_add(1),
        };
        self.zan_round_over(renchan, next_honba);
    }

    // ------------------------------------------------------------------
    // 局の終わりと半荘
    // ------------------------------------------------------------------

    fn is_bust(&self, score: i32) -> bool {
        match self.sanma.bust {
            Bust::ZeroOrBelow => score <= 0,
            Bust::BelowZero => score < 0,
        }
    }

    fn total_winds(&self) -> u8 {
        match self.sub_mode {
            super::game_mode::GameSubMode3P::Half => 2,
            _ => 1,
        }
    }

    /// ザンルールの半荘の始め方の確かめ。場風は東と南だけ（西入はない）：最初の場風 `start_wind` から、
    /// 半荘の長さの場が、南場までに収まること。局の場風 `round_wind` は、その範囲。親と起親は席0〜2。
    pub fn zan_check_start(
        &self,
        start_oya: u8,
        start_wind: u8,
        oya: u8,
        round_wind: u8,
    ) -> Result<(), String> {
        if start_oya as usize >= NP || oya as usize >= NP {
            return Err("親と起親は、席0〜2".into());
        }
        let winds = if self.sub_mode == super::game_mode::GameSubMode3P::Single {
            1
        } else {
            self.total_winds()
        };
        if start_wind as u16 + winds as u16 > 2 {
            return Err(format!(
                "ザンルールの場風は東と南だけ：最初の場風 {} から {} 場は、南場に収まらない",
                start_wind, winds
            ));
        }
        if round_wind < start_wind || round_wind as u16 >= start_wind as u16 + winds as u16 {
            return Err(format!(
                "局の場風 {} は、最初の場風 {} から {} 場の範囲にない",
                round_wind, start_wind, winds
            ));
        }
        Ok(())
    }

    /// 起親に近い人が上の順位（席の並び。1着から）。
    pub fn zan_ranks(&self) -> [u8; NP] {
        let start = self.zan.start.map_or(0, |(o, _)| o);
        let mut seats: Vec<u8> = (0..NP as u8).collect();
        seats.sort_by_key(|&s| {
            (
                -self.players[s as usize].score,
                (s as usize + NP - start as usize) % NP,
            )
        });
        [seats[0], seats[1], seats[2]]
    }

    fn zan_round_over(&mut self, renchan: bool, next_honba: u8) {
        self.zan_log(vec![("type", Value::String("end_kyoku".into()))]);
        self.round_end_scores = Some(self.players.iter().map(|p| p.score).collect());
        // トビ
        let busted: Vec<usize> = (0..NP)
            .filter(|&q| self.is_bust(self.players[q].score))
            .collect();
        if !busted.is_empty() {
            let mut receivers: Vec<usize> = (0..NP)
                .filter(|&q| self.zan.gainers[q] && !busted.contains(&q))
                .collect();
            if receivers.is_empty() {
                receivers = (0..NP).filter(|q| !busted.contains(q)).collect();
            }
            if !receivers.is_empty() {
                let each = self.sanma.chip_bust / receivers.len() as i32;
                for &b in &busted {
                    for &r in &receivers {
                        self.zan.chips[b] -= each;
                        self.zan.chips_tobi[b] -= each;
                        self.zan.chips[r] += each;
                        self.zan.chips_tobi[r] += each;
                    }
                }
            }
            return self.zan_end_game();
        }
        if self.sub_mode == super::game_mode::GameSubMode3P::Single {
            return self.zan_end_game();
        }
        let (start_oya, start_wind) = self.zan.start.unwrap_or((0, 0));
        let last_oya = (start_oya as usize + NP - 1) % NP;
        let all_last =
            self.round_wind + 1 >= start_wind + self.total_winds() && self.oya as usize == last_oya;
        if renchan {
            if all_last {
                let top = self.zan_ranks()[0];
                if top == self.oya {
                    self.zan.pending_honba = next_honba;
                    self.zan.stage = ZanStage::AllLast;
                    self.current_player = self.oya;
                    self.phase = Phase::WaitAct;
                    self.active_players = vec![self.oya];
                    return;
                }
            }
            return self.zan_next_round(true, next_honba);
        }
        if all_last {
            return self.zan_end_game();
        }
        self.zan_next_round(false, next_honba);
    }

    fn zan_next_round(&mut self, renchan: bool, honba: u8) {
        let (oya, wind) = if renchan {
            (self.oya, self.round_wind)
        } else {
            let o = (self.oya + 1) % NP as u8;
            let start_oya = self.zan.start.map_or(0, |(o, _)| o);
            (
                o,
                if o == start_oya {
                    self.round_wind + 1
                } else {
                    self.round_wind
                },
            )
        };
        let scores: Vec<i32> = self.players.iter().map(|p| p.score).collect();
        let sticks = self.riichi_sticks;
        self._initialize_round(oya, wind, honba, sticks, None, Some(scores));
        self.zan.renchan = renchan;
    }

    fn zan_end_game(&mut self) {
        self.zan.stage = ZanStage::Play;
        if self.sanma.leftover_sticks_to_top && self.riichi_sticks > 0 {
            let top = self.zan_ranks()[0] as usize;
            self.players[top].score += self.riichi_sticks as i32 * 1000;
            self.riichi_sticks = 0;
        }
        let ranks = self.zan_ranks();
        self.zan.final_ranks = Some(ranks);
        let second = self
            .sanma
            .chip_end(2, self.players[ranks[1] as usize].score);
        let third = self
            .sanma
            .chip_end(3, self.players[ranks[2] as usize].score);
        match (second, third) {
            (Ok(s), Ok(t)) => {
                self.zan.chips[ranks[1] as usize] += s;
                self.zan.chips_settle[ranks[1] as usize] += s;
                self.zan.chips[ranks[2] as usize] += t;
                self.zan.chips_settle[ranks[2] as usize] += t;
                self.zan.chips[ranks[0] as usize] -= s + t;
                self.zan.chips_settle[ranks[0] as usize] -= s + t;
            }
            (Err(e), _) | (_, Err(e)) => {
                self.last_error = Some(e);
            }
        }
        self.is_done = true;
        self.active_players.clear();
        let scores: Vec<i32> = self.players.iter().map(|p| p.score).collect();
        self.zan_log(vec![
            ("type", Value::String("end_game".into())),
            ("scores", serde_json::to_value(scores).expect("valid JSON")),
            (
                "chips",
                serde_json::to_value(self.zan.chips).expect("valid JSON"),
            ),
        ]);
    }

    /// ザンルールの局の始まり（配牌と親の最初のツモ）。
    pub(crate) fn zan_initialize_round(
        &mut self,
        oya: u8,
        round_wind: u8,
        honba: u8,
        kyotaku: u32,
        wall: Option<Vec<u8>>,
        scores: Option<Vec<i32>>,
    ) {
        self.oya = oya;
        self.kyoku_idx = oya;
        self.current_player = oya;
        self.honba = honba;
        self.riichi_sticks = kyotaku;
        self.round_wind = round_wind;
        for p in &mut self.players {
            p.reset_round();
        }
        self.zan.reset_round();
        self.zan.rounds_started += 1;
        if self.zan.start.is_none() {
            self.zan.start = Some((oya, round_wind));
        }
        self.is_done = false;
        self.current_claims = HashMap::new();
        self.pending_kan = None;
        self.is_rinshan_flag = false;
        self.is_first_turn = true;
        self.riichi_pending_acceptance = None;
        self.turn_count = 0;
        self.needs_initialize_next_round = false;
        self.last_discard = None;
        self.win_results.clear();
        self.round_end_scores = None;
        self.riichi_sutehais = [None; NP];
        self.last_tedashis = [None; NP];
        if let Some(s) = scores {
            for (i, &sc) in s.iter().enumerate().take(NP) {
                self.players[i].score = sc;
            }
        }
        match wall {
            Some(w) => self.wall.load_wall(w),
            None => self.wall.shuffle(),
        }
        for _ in 0..3 {
            for idx in 0..NP {
                let p = (idx + oya as usize) % NP;
                for _ in 0..4 {
                    let t = self.wall.tiles.pop().expect("wall has tiles to deal");
                    self.players[p].hand.push(t);
                }
            }
        }
        for idx in 0..NP {
            let p = (idx + oya as usize) % NP;
            let t = self.wall.tiles.pop().expect("wall has tiles to deal");
            self.players[p].hand.push(t);
        }
        for p in &mut self.players {
            p.hand.sort();
        }
        self.wall.drawable_count = (self.wall.tiles.len() as u8) - self.wall.dead_wall_size();
        if !self.skip_mjai_logging {
            let tehais: Vec<Vec<String>> = self
                .players
                .iter()
                .map(|p| p.hand.iter().map(|&t| self.zan_mjai(t)).collect())
                .collect();
            let scores: Vec<i32> = self.players.iter().map(|p| p.score).collect();
            let dora = self.zan_mjai(self.wall.dora_indicators[0]);
            self.zan_log(vec![
                ("type", Value::String("start_kyoku".into())),
                (
                    "bakaze",
                    Value::String(["E", "S", "W", "N"][(round_wind % 4) as usize].into()),
                ),
                ("kyoku", Value::Number((oya + 1).into())),
                ("honba", Value::Number(honba.into())),
                ("kyotaku", Value::Number(kyotaku.into())),
                ("oya", Value::Number(oya.into())),
                ("scores", serde_json::to_value(scores).expect("valid JSON")),
                ("dora_marker", Value::String(dora)),
                ("tehais", serde_json::to_value(tehais).expect("valid JSON")),
            ]);
        }
        self.zan_draw(oya);
    }
}

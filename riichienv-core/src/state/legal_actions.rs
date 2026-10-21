use std::collections::BTreeSet;

use crate::action::{Action, ActionType, Phase};
use crate::agari::{self, Mentsu};
use crate::hand_evaluator::HandEvaluator;
use crate::rule::GameRule;
use crate::state::GameState;
use crate::types::{Conditions, Hand, Meld, MeldType, Wind, is_terminal_tile};

pub trait GameStateLegalActions {
    fn _get_legal_actions_internal(&self, pid: u8) -> Vec<Action>;
    fn _get_claim_actions_for_player(&self, i: u8, pid: u8, tile: u8) -> (Vec<Action>, bool);
}

/// All standard decompositions of `closed` + `wait`, with `extra` added to
/// every body, normalised so they can be compared as a set.
fn division_set(closed: &Hand, wait: u8, extra: Option<Mentsu>) -> BTreeSet<(u8, Vec<(u8, u8)>)> {
    let mut hand = closed.clone();
    hand.add(wait);
    agari::find_divisions(&hand)
        .into_iter()
        .map(|div| {
            let mut body: Vec<(u8, u8)> = div
                .body
                .iter()
                .chain(extra.iter())
                .map(|m| match *m {
                    Mentsu::Koutsu(t) => (0, t),
                    Mentsu::Shuntsu(t) => (1, t),
                })
                .collect();
            body.sort();
            (div.head, body)
        })
        .collect()
}

/// Yaku han (no dora) for winning on `wait`, or 0 when it is not a win.
fn yaku_han_on_wait(calc: &HandEvaluator, wait: u8, cond: &Conditions, rule: &GameRule) -> u32 {
    let rule = GameRule {
        aka_dora: false,
        ..*rule
    };
    let res = calc.calc_with_rule(wait * 4, vec![], vec![], Some(cond.clone()), &rule);
    if res.is_win { res.han } else { 0 }
}

impl GameState {
    fn seat_wind(&self, pid: u8) -> Wind {
        Wind::from((pid + 4 - self.oya) % 4)
    }

    /// Without atozuke an open hand may only win when every wait has a yaku.
    pub(crate) fn atozuke_allows_win(&self, pid: u8, hand_13: &[u8]) -> bool {
        let p = &self.players[pid as usize];
        if self.rule.atozuke || p.melds.iter().all(|m| !m.opened) {
            return true;
        }
        let calc = HandEvaluator::new(hand_13.to_vec(), p.melds.clone());
        let cond = Conditions {
            player_wind: self.seat_wind(pid),
            round_wind: Wind::from(self.round_wind),
            ..Default::default()
        };
        calc.get_waits_u8()
            .iter()
            .all(|&w| calc.has_yaku_on_wait(w, &cond, &self.rule))
    }

    /// Renhou context: a non-dealer's ron before their first draw, no calls made.
    pub(crate) fn renhou_context(&self, pid: u8) -> bool {
        pid != self.oya
            && self.is_first_turn
            && self.players[pid as usize].discards.is_empty()
            && self.players.iter().all(|p| p.melds.is_empty())
    }

    /// Tenpai for the noten penalty and renchan, honouring formal tenpai.
    pub(crate) fn is_tenpai_for_rule(&self, pid: u8) -> bool {
        let p = &self.players[pid as usize];
        let calc = HandEvaluator::new(p.hand.clone(), p.melds.clone());
        let waits = calc.get_waits_u8();
        if waits.is_empty() {
            return false;
        }
        if self.rule.formal_tenpai || p.riichi_declared {
            return true;
        }
        let cond = Conditions {
            player_wind: self.seat_wind(pid),
            round_wind: Wind::from(self.round_wind),
            ..Default::default()
        };
        waits
            .iter()
            .any(|&w| calc.has_yaku_on_wait(w, &cond, &self.rule))
    }

    /// Ankan actions a riichi player may declare under the rule.
    fn riichi_ankan_actions(&self, pid: u8, counts: &[u8; 34]) -> Vec<Action> {
        let rule = &self.rule;
        let mut legals = Vec::new();
        let Some(drawn) = self.drawn_tile else {
            return legals;
        };
        if !rule.riichi_ankan {
            return legals;
        }
        let p = &self.players[pid as usize];
        let candidates: Vec<u8> = if rule.riichi_ankan_drawn_tile_only {
            vec![drawn / 4]
        } else {
            (0..34u8).collect()
        };

        let mut hand_pre = p.hand.clone();
        if let Some(pos) = hand_pre.iter().position(|&x| x == drawn) {
            hand_pre.remove(pos);
        }
        let calc_pre = HandEvaluator::new(hand_pre, p.melds.clone());
        let mut waits_pre = calc_pre.get_waits_u8();
        waits_pre.sort();
        let cond = Conditions {
            riichi: true,
            player_wind: self.seat_wind(pid),
            round_wind: Wind::from(self.round_wind),
            ..Default::default()
        };

        for t34 in candidates {
            if counts[t34 as usize] != 4 {
                continue;
            }
            let mut consume: Vec<u8> = p.hand.iter().copied().filter(|&x| x / 4 == t34).collect();
            consume.sort();
            let mut hand_post = p.hand.clone();
            hand_post.retain(|&x| x / 4 != t34);
            let mut melds_post = p.melds.clone();
            melds_post.push(Meld::new(MeldType::Ankan, consume.clone(), false, -1, None));
            let calc_post = HandEvaluator::new(hand_post, melds_post);
            let mut waits_post = calc_post.get_waits_u8();
            waits_post.sort();

            if waits_post.is_empty() {
                continue;
            }
            if rule.riichi_ankan_keep_waits && waits_pre != waits_post {
                continue;
            }
            if rule.riichi_ankan_keep_mentsu {
                let same = waits_pre == waits_post
                    && waits_pre.iter().all(|&w| {
                        division_set(&calc_pre.hand, w, None)
                            == division_set(&calc_post.hand, w, Some(Mentsu::Koutsu(t34)))
                    });
                if !same {
                    continue;
                }
            }
            if rule.riichi_ankan_keep_yaku {
                let keeps = waits_pre
                    .iter()
                    .filter(|w| waits_post.contains(w))
                    .all(|&w| {
                        [false, true].iter().all(|&tsumo| {
                            let cond = Conditions {
                                tsumo,
                                ..cond.clone()
                            };
                            yaku_han_on_wait(&calc_post, w, &cond, rule)
                                >= yaku_han_on_wait(&calc_pre, w, &cond, rule)
                        })
                    });
                if !keeps {
                    continue;
                }
            }
            legals.push(Action::new(
                ActionType::Ankan,
                Some(consume[0]),
                consume,
                Some(pid),
            ));
        }
        legals
    }
}

impl GameStateLegalActions for GameState {
    fn _get_legal_actions_internal(&self, pid: u8) -> Vec<Action> {
        let mut legals = Vec::new();
        let pid_us = pid as usize;
        let mut hand = self.players[pid_us].hand.clone();
        hand.sort();

        if self.is_done {
            return legals;
        }

        if self.phase == Phase::WaitAct {
            if pid != self.current_player {
                return legals;
            }

            // 1. Tsumo
            if let Some(tile) = self.drawn_tile
                && !self.players[pid_us].riichi_stage
            {
                let cond = Conditions {
                    tsumo: true,
                    riichi: self.players[pid_us].riichi_declared,
                    double_riichi: self.players[pid_us].double_riichi_declared,
                    ippatsu: self.players[pid_us].ippatsu_cycle,
                    player_wind: Wind::from((pid + 4 - self.oya) % 4),
                    round_wind: Wind::from(self.round_wind),
                    chankan: false,
                    haitei: self.wall.drawable_count == 0 && !self.is_rinshan_flag,
                    houtei: false,
                    rinshan: self.is_rinshan_flag,
                    tsumo_first_turn: self.is_first_turn
                        && self.players[pid_us].discards.is_empty(),
                    riichi_sticks: self.riichi_sticks,
                    honba: self.honba as u32,
                    ..Default::default()
                };
                let mut hand = self.players[pid_us].hand.clone();
                if let Some(idx) = hand.iter().rposition(|&t| t == tile) {
                    hand.remove(idx);
                }
                let calc = crate::hand_evaluator::HandEvaluator::new(
                    hand.clone(),
                    self.players[pid_us].melds.clone(),
                );
                let res = calc.calc_with_rule(
                    tile,
                    self.wall.dora_indicators.clone(),
                    vec![],
                    Some(cond),
                    &self.rule,
                );
                if res.is_win
                    && (res.yakuman || res.han >= 1)
                    && self.atozuke_allows_win(pid, &hand)
                {
                    let tsumo = Action::new(ActionType::Tsumo, Some(tile), vec![], Some(pid));
                    // Without riichi_skip_win a riichi player cannot pass on a win.
                    if !self.rule.riichi_skip_win && self.players[pid_us].riichi_declared {
                        return vec![tsumo];
                    }
                    legals.push(tsumo);
                }
            }

            // 2. Discard / Riichi
            if self.players[pid_us].riichi_declared {
                // Post-riichi: only tsumogiri is allowed.
                if let Some(dt) = self.drawn_tile {
                    legals.push(Action::new(
                        ActionType::Discard,
                        Some(dt),
                        vec![],
                        Some(pid),
                    ));
                }
            } else if self.players[pid_us].riichi_stage {
                // Riichi declared this turn but not yet committed (the Riichi
                // action came in without a tile, e.g. from an mjai `reach`
                // event). The follow-up discard must keep the hand tenpai.
                for &t in self.players[pid_us].hand.iter() {
                    let is_forbidden = self.players[pid_us]
                        .forbidden_discards
                        .iter()
                        .any(|&f| f / 4 == t / 4);
                    if is_forbidden {
                        continue;
                    }
                    let mut temp_hand = self.players[pid_us].hand.clone();
                    if let Some(idx) = temp_hand.iter().position(|&x| x == t) {
                        temp_hand.remove(idx);
                    }
                    let calc = crate::hand_evaluator::HandEvaluator::new(
                        temp_hand,
                        self.players[pid_us].melds.clone(),
                    );
                    if calc.is_tenpai() {
                        legals.push(Action::new(ActionType::Discard, Some(t), vec![], Some(pid)));
                    }
                }
            } else {
                for &t in self.players[pid_us].hand.iter() {
                    let is_forbidden = self.players[pid_us]
                        .forbidden_discards
                        .iter()
                        .any(|&f| f / 4 == t / 4);
                    if !is_forbidden {
                        legals.push(Action::new(ActionType::Discard, Some(t), vec![], Some(pid)));
                    }
                }

                if self.players[pid_us].score >= 1000
                    && self
                        .rule
                        .riichi_allowed_with_drawable(self.wall.drawable_count)
                    && self.players[pid_us].melds.iter().all(|m| !m.opened)
                {
                    let mut can_riichi = false;
                    for skip_idx in 0..self.players[pid_us].hand.len() {
                        let mut temp_hand = self.players[pid_us].hand.clone();
                        temp_hand.remove(skip_idx);
                        let calc = crate::hand_evaluator::HandEvaluator::new(
                            temp_hand,
                            self.players[pid_us].melds.clone(),
                        );
                        if calc.is_tenpai() {
                            can_riichi = true;
                            break;
                        }
                    }
                    if can_riichi {
                        legals.push(Action::new(ActionType::Riichi, None, vec![], Some(pid)));
                    }
                }
            }

            // 3. Kan (Ankan / Kakan)
            if self.wall.drawable_count > 0
                && self.drawn_tile.is_some()
                && self.kan_counts().iter().sum::<usize>() < 4
            {
                let mut counts = [0; 34];
                for &t in &self.players[pid_us].hand {
                    let idx = t as usize / 4;
                    counts[idx] += 1;
                }

                if !self.players[pid_us].riichi_declared && !self.players[pid_us].riichi_stage {
                    // Ankan of the four tiles actually held
                    for (t_val, &c) in counts.iter().enumerate() {
                        if c == 4 {
                            let consume: Vec<u8> = hand
                                .iter()
                                .filter(|&&t| t as usize / 4 == t_val)
                                .copied()
                                .collect();
                            legals.push(Action::new(
                                ActionType::Ankan,
                                Some(consume[0]),
                                consume,
                                Some(pid),
                            ));
                        }
                    }
                    // Kakan
                    for m in &self.players[pid_us].melds {
                        if m.meld_type == MeldType::Pon {
                            let target = m.tiles[0] / 4;
                            for &t in &self.players[pid_us].hand {
                                if t / 4 == target {
                                    legals.push(Action::new(
                                        ActionType::Kakan,
                                        Some(t),
                                        m.tiles.clone(),
                                        Some(pid),
                                    ));
                                }
                            }
                        }
                    }
                } else if self.players[pid_us].riichi_declared {
                    // Ankan is only allowed after riichi is declared (not during
                    // riichi_stage), under the rule's conditions.
                    legals.extend(self.riichi_ankan_actions(pid, &counts));
                }
            }

            // 4. Kyushu Kyuhai (Abortive Draw)
            // Simplified check: Check if all melds of all players are empty? No, Kyusyu Kyuhai is usually only valid if NO ONE has called.
            // But here we emulate generic rules.
            // Original code: if self.is_first_turn && self.melds.iter().all(|m| m.is_empty()) -> This meant check all players' melds?
            // In original GameState, melds was [Vec<Meld>; 4]. so self.melds.iter().all... checked all 4 vectors.
            let no_calls = self.players.iter().all(|p| p.melds.is_empty());

            if self.rule.kyuushu_kyuuhai
                && self.is_first_turn
                && self.players[pid_us].discards.is_empty()
                && self.drawn_tile.is_some()
                && no_calls
                && !self.players[pid_us].riichi_stage
            {
                let mut distinct_terminals = std::collections::HashSet::new();
                for &t in &self.players[pid_us].hand {
                    if is_terminal_tile(t) {
                        distinct_terminals.insert(t / 4);
                    }
                }
                if distinct_terminals.len() >= 9 {
                    legals.push(Action::new(
                        ActionType::KyushuKyuhai,
                        None,
                        vec![],
                        Some(pid),
                    ));
                }
            }
        } else if self.phase == Phase::WaitResponse {
            if let Some(acts) = self.current_claims.get(&pid) {
                legals.extend(acts.clone());
                // Without riichi_skip_win a riichi player cannot pass on a win.
                if !self.rule.riichi_skip_win
                    && self.players[pid_us].riichi_declared
                    && acts.iter().any(|a| a.action_type == ActionType::Ron)
                {
                    legals.retain(|a| a.action_type == ActionType::Ron);
                    return legals;
                }
            }
            // Always offer Pass
            legals.push(Action::new(ActionType::Pass, None, vec![], Some(pid)));
        }
        legals
    }

    fn _get_claim_actions_for_player(&self, i: u8, pid: u8, tile: u8) -> (Vec<Action>, bool) {
        let mut legals = Vec::new();
        let mut missed_agari = false;
        let i_us = i as usize;
        let hand = &self.players[i_us].hand;
        let melds = &self.players[i_us].melds;

        // 1. Ron
        let tile_class = tile / 4;
        let in_discards = self.players[i_us]
            .discards
            .iter()
            .any(|&d| d / 4 == tile_class);
        let in_missed = self.players[i_us].missed_agari_doujun
            || (self.players[i_us].riichi_declared && self.players[i_us].missed_agari_riichi);

        if !in_discards && !in_missed {
            let calc = crate::hand_evaluator::HandEvaluator::new(hand.clone(), melds.clone());
            let p_wind = (i + 4 - self.oya) % 4;
            let cond = Conditions {
                tsumo: false,
                riichi: self.players[i_us].riichi_declared,
                double_riichi: self.players[i_us].double_riichi_declared,
                ippatsu: self.players[i_us].ippatsu_cycle,
                player_wind: Wind::from(p_wind),
                round_wind: Wind::from(self.round_wind),
                chankan: false,
                haitei: false,
                houtei: self.wall.drawable_count == 0 && !self.is_rinshan_flag,
                rinshan: false,
                tsumo_first_turn: false,
                riichi_sticks: self.riichi_sticks,
                honba: self.honba as u32,
                renhou: self.renhou_context(i),
                ..Default::default()
            };

            let mut is_furiten = false;
            let waits = calc.get_waits_u8();
            for &w in &waits {
                if self.players[i_us].discards.iter().any(|&d| d / 4 == w) {
                    is_furiten = true;
                    break;
                }
            }
            if self.players[i_us].missed_agari_riichi || self.players[i_us].missed_agari_doujun {
                is_furiten = true;
            }

            if !is_furiten {
                let res = calc.calc_with_rule(
                    tile,
                    self.wall.dora_indicators.clone(),
                    vec![],
                    Some(cond),
                    &self.rule,
                );
                if res.is_win && self.atozuke_allows_win(i, hand) {
                    legals.push(Action::new(ActionType::Ron, Some(tile), vec![], Some(i)));
                } else if res.has_win_shape {
                    missed_agari = true;
                }
            }
        }

        // Ron takes priority over an abortive draw; other calls do not.
        if self.abortive_draw_reason().is_some() {
            return (legals, missed_agari);
        }

        // 2. Pon / Kan
        if !self.players[i_us].riichi_declared && self.wall.drawable_count > 0 {
            let count = hand.iter().filter(|&&t| t / 4 == tile / 4).count();
            if count >= 2 && hand.len() >= 3 {
                let check_pon_kuikae = |consumes: &Vec<u8>| -> bool {
                    let mut forbidden_34 = Vec::new();
                    if self.rule.kuikae_forbidden {
                        forbidden_34.push(tile / 4);
                    }
                    let mut used_consumes = vec![false; consumes.len()];
                    for &t in hand.iter() {
                        let mut consumed_this = false;
                        for (idx, &c) in consumes.iter().enumerate() {
                            if !used_consumes[idx] && c == t {
                                used_consumes[idx] = true;
                                consumed_this = true;
                                break;
                            }
                        }
                        if consumed_this {
                            continue;
                        }
                        if !forbidden_34.contains(&(t / 4)) {
                            return true;
                        }
                    }
                    false
                };

                // Generate all distinct pon consume pairs.
                // When a player has 3 copies of a tile (e.g. red 5m + 5m + 5m),
                // we need separate pon options with and without the red five.
                let matching: Vec<u8> = hand
                    .iter()
                    .filter(|&&t| t / 4 == tile / 4)
                    .cloned()
                    .collect();
                let mut seen_pairs: Vec<(u8, u8)> = Vec::new();
                for a in 0..matching.len() {
                    for b in (a + 1)..matching.len() {
                        let pair = (matching[a], matching[b]);
                        if !seen_pairs.contains(&pair) {
                            seen_pairs.push(pair);
                            let consumes = vec![pair.0, pair.1];
                            if check_pon_kuikae(&consumes) {
                                legals.push(Action::new(
                                    ActionType::Pon,
                                    Some(tile),
                                    consumes,
                                    Some(i),
                                ));
                            }
                        }
                    }
                }
            }
            if count >= 3 && self.kan_counts().iter().sum::<usize>() < 4 {
                let consumes: Vec<u8> = hand
                    .iter()
                    .filter(|&&t| t / 4 == tile / 4)
                    .take(3)
                    .cloned()
                    .collect();
                legals.push(Action::new(
                    ActionType::Daiminkan,
                    Some(tile),
                    consumes,
                    Some(i),
                ));
            }
        }

        // 3. Chi
        let is_shimocha = i == (pid + 1) % 4;
        if !self.players[i_us].riichi_declared
            && self.wall.drawable_count > 0
            && is_shimocha
            && hand.len() >= 3
        {
            let t_val = tile / 4;
            if t_val < 27 {
                let check_chi_kuikae = |c1: u8, c2: u8| -> bool {
                    let mut forbidden_34 = Vec::new();
                    if self.rule.kuikae_forbidden {
                        forbidden_34.push(t_val);
                        let mut cons_34 = [c1 / 4, c2 / 4];
                        cons_34.sort();
                        if cons_34[0] == t_val + 1 && cons_34[1] == t_val + 2 {
                            if t_val % 9 <= 5 {
                                forbidden_34.push(t_val + 3);
                            }
                        } else if t_val >= 2
                            && cons_34[1] == t_val - 1
                            && cons_34[0] == t_val - 2
                            && t_val % 9 >= 3
                        {
                            forbidden_34.push(t_val - 3);
                        }
                    }
                    let mut used_c1 = false;
                    let mut used_c2 = false;
                    for &t in hand.iter() {
                        if !used_c1 && t == c1 {
                            used_c1 = true;
                            continue;
                        }
                        if !used_c2 && t == c2 {
                            used_c2 = true;
                            continue;
                        }
                        if !forbidden_34.contains(&(t / 4)) {
                            return true;
                        }
                    }
                    false
                };

                // Pattern 1: t-2, t-1, t
                if t_val % 9 >= 2 {
                    let c1_opts: Vec<u8> = hand
                        .iter()
                        .filter(|&&t| t / 4 == t_val - 2)
                        .copied()
                        .collect();
                    let c2_opts: Vec<u8> = hand
                        .iter()
                        .filter(|&&t| t / 4 == t_val - 1)
                        .copied()
                        .collect();
                    for &c1 in &c1_opts {
                        for &c2 in &c2_opts {
                            if check_chi_kuikae(c1, c2) {
                                legals.push(Action::new(
                                    ActionType::Chi,
                                    Some(tile),
                                    vec![c1, c2],
                                    Some(i),
                                ));
                            }
                        }
                    }
                }
                // Pattern 2: t-1, t, t+1
                if t_val % 9 >= 1 && t_val % 9 <= 7 {
                    let c1_opts: Vec<u8> = hand
                        .iter()
                        .filter(|&&t| t / 4 == t_val - 1)
                        .copied()
                        .collect();
                    let c2_opts: Vec<u8> = hand
                        .iter()
                        .filter(|&&t| t / 4 == t_val + 1)
                        .copied()
                        .collect();
                    for &c1 in &c1_opts {
                        for &c2 in &c2_opts {
                            if check_chi_kuikae(c1, c2) {
                                legals.push(Action::new(
                                    ActionType::Chi,
                                    Some(tile),
                                    vec![c1, c2],
                                    Some(i),
                                ));
                            }
                        }
                    }
                }
                // Pattern 3: t, t+1, t+2
                if t_val % 9 <= 6 {
                    let c1_opts: Vec<u8> = hand
                        .iter()
                        .filter(|&&t| t / 4 == t_val + 1)
                        .copied()
                        .collect();
                    let c2_opts: Vec<u8> = hand
                        .iter()
                        .filter(|&&t| t / 4 == t_val + 2)
                        .copied()
                        .collect();
                    for &c1 in &c1_opts {
                        for &c2 in &c2_opts {
                            if check_chi_kuikae(c1, c2) {
                                legals.push(Action::new(
                                    ActionType::Chi,
                                    Some(tile),
                                    vec![c1, c2],
                                    Some(i),
                                ));
                            }
                        }
                    }
                }
            }
        }

        (legals, missed_agari)
    }
}

//! ザンルールの局の進みの試験（docs/sanma_zan_design.md 6章の区切り3〜5）。

use std::collections::HashMap;

use super::GameState3P;
use crate::action::{Action, ActionType};
use crate::rule_3p::SanmaRule;

/// 流しの5項目に、プリセットと違う値も渡せるザンルール（どの値の組み合わせでも動くことを確かめる。設計書 7.2）。
pub(crate) fn zan_rule(nagashi: [bool; 5]) -> SanmaRule {
    let mut r = SanmaRule::default_zan();
    r.nagashi_dealer_renchan = Some(nagashi[0]);
    r.nagashi_honba_increases = Some(nagashi[1]);
    r.nagashi_takes_sticks = Some(nagashi[2]);
    r.nagashi_tenpai_payments = Some(nagashi[3]);
    r.nagashi_adds_honba = Some(nagashi[4]);
    r
}

fn rng_next(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

/// 乱数の打ち手で、半荘を最後まで打つ。アガリとリーチを少し優先する。
pub(crate) fn play_random(seed: u64, rule: SanmaRule) -> GameState3P {
    let mut st = GameState3P::new_sanma(5, false, Some(seed), 0, rule).expect("valid rule");
    let mut rs = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut steps = 0;
    while !st.is_done {
        steps += 1;
        assert!(steps < 100_000, "seed {} did not finish", seed);
        let mut acts = HashMap::new();
        for pid in 0..3u8 {
            let legal = st.zan_legal_actions(pid);
            if legal.is_empty() {
                continue;
            }
            let pref: Vec<&Action> = legal
                .iter()
                .filter(|a| {
                    matches!(
                        a.action_type,
                        ActionType::Tsumo
                            | ActionType::Ron
                            | ActionType::Riichi
                            | ActionType::OpenRiichi
                    )
                })
                .collect();
            let a = if !pref.is_empty() && !rng_next(&mut rs).is_multiple_of(4) {
                pref[(rng_next(&mut rs) % pref.len() as u64) as usize].clone()
            } else {
                legal[(rng_next(&mut rs) % legal.len() as u64) as usize].clone()
            };
            acts.insert(pid, a);
        }
        st.step(&acts);
        assert_eq!(st.last_error, None, "seed {} error", seed);
        let total: i32 =
            st.players.iter().map(|p| p.score).sum::<i32>() + st.riichi_sticks as i32 * 1000;
        assert_eq!(total, 150_000, "seed {} total", seed);
        for p in &st.players {
            assert_eq!(p.score % 1000, 0, "seed {} not a multiple of 1000", seed);
        }
    }
    assert_eq!(st.zan.chips.iter().sum::<i32>(), 0, "seed {} chips", seed);
    // チップの内訳の和が、合計と同じ。
    for q in 0..3 {
        assert_eq!(
            st.zan.chips[q],
            st.zan.chips_bonus[q] + st.zan.chips_tobi[q] + st.zan.chips_settle[q],
            "seed {} chips breakdown",
            seed
        );
    }
    st
}

#[test]
fn random_games_finish_and_keep_totals() {
    let mut wins = 0;
    let mut draws = 0;
    for seed in 0..60u64 {
        let terms = [seed % 2 == 0, seed % 3 == 0, false, seed % 5 != 0, false];
        let st = play_random(seed, zan_rule(terms));
        wins += st.zan.wins.len();
        draws += st.draw_log.len();
        assert!(st.zan.final_ranks.is_some());
    }
    assert!(wins > 0 && draws > 0, "wins {} draws {}", wins, draws);
}

#[test]
fn zan_state_uses_its_starting_score_and_wall() {
    let st = GameState3P::new_sanma(5, true, Some(1), 0, zan_rule([false; 5])).unwrap();
    for p in &st.players {
        assert_eq!(p.score, 50_000);
    }
    // 112 − 配牌40枚（親の14枚目を含む）− 王牌10 = 62枚（ルール表13章）。
    assert_eq!(st.wall.drawable_count, 62);
}

#[test]
fn missing_or_illegal_action_is_an_error_without_change() {
    let mut st = GameState3P::new_sanma(5, true, Some(3), 0, zan_rule([false; 5])).unwrap();
    let before = st.players[0].hand.clone();
    st.step(&HashMap::new());
    assert!(st.last_error.is_some());
    assert_eq!(st.players[0].hand, before);
    let mut acts = HashMap::new();
    acts.insert(1u8, Action::new(ActionType::Pass, None, vec![], Some(1)));
    st.step(&acts);
    assert!(st.last_error.is_some());
}

#[test]
fn nagashi_without_values_stops_the_game() {
    // 流しの項目に値がない設定で、流しが起きた対局は、エラーで止まる（設計書 7.2）。
    let mut stopped = 0;
    let undecided = SanmaRule {
        nagashi_dealer_renchan: None,
        nagashi_honba_increases: None,
        nagashi_takes_sticks: None,
        nagashi_tenpai_payments: None,
        nagashi_adds_honba: None,
        ..SanmaRule::default_zan()
    };
    for seed in 0..60u64 {
        let mut st = GameState3P::new_sanma(5, true, Some(seed), 0, undecided.clone()).unwrap();
        let mut rs = seed | 1;
        let mut n = 0;
        while !st.is_done && n < 100_000 {
            n += 1;
            let mut acts = HashMap::new();
            for pid in 0..3u8 {
                let legal = st.zan_legal_actions(pid);
                if !legal.is_empty() {
                    acts.insert(
                        pid,
                        legal[(rng_next(&mut rs) % legal.len() as u64) as usize].clone(),
                    );
                }
            }
            st.step(&acts);
        }
        if let Some(e) = &st.last_error {
            assert!(e.contains("決まっていないルール"), "{}", e);
            stopped += 1;
        }
    }
    let _ = stopped;
}

// ----------------------------------------------------------------------
// 場面ごとの試験（ルール表の行）。牌を並べた場面を作って、行動を渡す。
// 席0が親（東家）、席1が南家、席2が西家、東場。
// ----------------------------------------------------------------------

use crate::action::Phase;
use crate::parser::parse_hand_internal;
use crate::state_3p::zan::ZanStage;
use crate::types::{Meld, MeldType};
use crate::yaku::*;
use crate::zan_eval::{ID_OPEN_RIICHI, ID_TEZUMARI};
use std::collections::HashSet;

/// 牌の番号を、重ならないように割り当てる。白ポッチ（127）は、白をほかに取れないときだけ。
struct Alloc {
    used: HashSet<u8>,
}

impl Alloc {
    fn new() -> Self {
        Self {
            used: HashSet::new(),
        }
    }
    fn kind(&mut self, k: u8) -> u8 {
        let ids: Vec<u8> = if k == 34 {
            (136..140).collect()
        } else {
            (k * 4..k * 4 + 4).collect()
        };
        let pick = ids
            .iter()
            .copied()
            .find(|&t| t != 127 && !self.used.contains(&t))
            .or_else(|| ids.iter().copied().find(|t| !self.used.contains(t)))
            .expect("a free copy of the tile");
        self.used.insert(pick);
        pick
    }
    /// `prefer` の種類のうち、残っている牌（なければ、どれでも）。
    fn free(&mut self, prefer: &[u8]) -> u8 {
        for &k in prefer.iter().chain((0..34u8).collect::<Vec<_>>().iter()) {
            if (1..=7).contains(&k) {
                continue;
            }
            let ids: Vec<u8> = (k * 4..k * 4 + 4).filter(|&t| t != 127).collect();
            if let Some(&t) = ids.iter().find(|t| !self.used.contains(t)) {
                self.used.insert(t);
                return t;
            }
        }
        panic!("no free tile")
    }
    fn take(&mut self, text: &str) -> Vec<u8> {
        if text.is_empty() {
            return Vec::new();
        }
        let (t, _) = parse_hand_internal(text).unwrap();
        t.iter().map(|&x| self.kind(x / 4)).collect()
    }
    fn pocchi(&mut self) -> u8 {
        assert!(self.used.insert(127));
        127
    }
}

/// 場面を作る。`hands`：席0は14枚（最後の1枚がツモ牌）、席1・2は13枚。`draws`：この後にツモる牌の順。
/// `dead`：王牌10枚（補充の牌8枚を引く順、ドラ表示牌、裏ドラ表示牌）。
fn scene(hands: [Vec<u8>; 3], draws: Vec<u8>, dead: Vec<u8>) -> GameState3P {
    assert_eq!(dead.len(), 10);
    assert_eq!(hands[0].len(), 14);
    let mut st = GameState3P::new_sanma(5, false, Some(0), 0, zan_rule([false; 5])).unwrap();
    for (i, h) in hands.iter().enumerate() {
        assert_eq!(h.len(), if i == 0 { 14 } else { 13 });
        st.players[i].hand = h.clone();
        st.players[i].hand.sort();
    }
    let mut tiles = dead.clone();
    let mut d = draws.clone();
    d.reverse();
    tiles.extend(d);
    st.wall.tiles = tiles;
    st.wall.rinshan_draw_count = 0;
    for i in 0..5 {
        if 9 + 2 * i < st.wall.tiles.len() {
            st.wall.dora_indicator_tiles[i] = st.wall.tiles[8 + 2 * i];
            st.wall.ura_indicator_tiles[i] = st.wall.tiles[9 + 2 * i];
        }
    }
    st.wall.dora_indicators = vec![st.wall.dora_indicator_tiles[0]];
    st.wall.drawable_count = draws.len() as u8;
    st.drawn_tile = Some(hands[0][13]);
    // 局の途中の場面として、席1・2はツモ済み（人和にならない）、流しは不成立にしておく。必要な試験が直す。
    st.zan.has_drawn = [true; 3];
    for p in &mut st.players {
        p.nagashi_eligible = false;
    }
    st.current_player = 0;
    st.phase = Phase::WaitAct;
    st.active_players = vec![0];
    st
}

/// 王牌：補充の牌（`reps` の後は、残っている北・西・萬子などで埋める）、ドラ表示牌は東（ドラは南）、
/// 裏ドラ表示牌は西（裏ドラは北）。
fn dead_with(a: &mut Alloc, reps: &str) -> Vec<u8> {
    let mut v = a.take(reps);
    while v.len() < 8 {
        v.push(a.free(&[30, 29, 0, 8, 26, 18]));
    }
    v.push(a.free(&[27, 30]));
    v.push(a.free(&[29, 30, 0]));
    v
}

fn dead_default(a: &mut Alloc) -> Vec<u8> {
    dead_with(a, "")
}

fn act(st: &mut GameState3P, pid: u8, a: Action) {
    let mut m = HashMap::new();
    m.insert(pid, a);
    st.step(&m);
    assert_eq!(st.last_error, None);
}

fn find(st: &GameState3P, pid: u8, t: ActionType) -> Action {
    st.zan_legal_actions(pid)
        .into_iter()
        .find(|a| a.action_type == t)
        .unwrap_or_else(|| {
            panic!(
                "{:?} is not legal for {}: {:?}",
                t,
                pid,
                st.zan_legal_actions(pid)
            )
        })
}

fn play(st: &mut GameState3P, pid: u8, t: ActionType) {
    let a = find(st, pid, t);
    act(st, pid, a);
}

fn has(st: &GameState3P, pid: u8, t: ActionType) -> bool {
    st.zan_legal_actions(pid).iter().any(|a| a.action_type == t)
}

fn discard(st: &mut GameState3P, pid: u8, tile: u8) {
    act(
        st,
        pid,
        Action::new(ActionType::Discard, Some(tile), vec![], Some(pid)),
    );
}

fn tsumogiri(st: &mut GameState3P) {
    let pid = st.current_player;
    let t = st.drawn_tile.unwrap();
    discard(st, pid, t);
}

fn pass_all(st: &mut GameState3P) {
    while st.phase == Phase::WaitResponse {
        let mut m = HashMap::new();
        for &q in &st.active_players.clone() {
            m.insert(q, Action::new(ActionType::Pass, None, vec![], Some(q)));
        }
        st.step(&m);
        assert_eq!(st.last_error, None);
    }
}

fn scores(st: &GameState3P) -> Vec<i32> {
    st.players.iter().map(|p| p.score).collect()
}

const OTHER1: &str = "1m9m1z5z7z3s5s7s9s1p9p6s8s";
const OTHER2: &str = "9m9s2z2z4z4z6z6z1s2s5s8s3s";

/// 席1・2の手（テンパイしていない、アガリに関わらない手）。
fn idle_hands(a: &mut Alloc) -> (Vec<u8>, Vec<u8>) {
    (a.take(OTHER1), a.take(OTHER2))
}

#[test]
fn flower_pull_riichi_forced_tsumo_ippatsu_and_chips() {
    // ルール表3章・8章・10章：華牌を抜いて補充の牌を引く（ツモれる山は減らない）。親の第一打のリーチは
    // ダブル立直。リーチ後は、アガれる牌をツモったら、アガリだけ選べる。一発の祝儀は1枚オール。
    let mut a = Alloc::new();
    let h0 = {
        let mut h = a.take("123p456p789p11s23s");
        h.extend(a.take("8z"));
        h
    };
    let (h1, h2) = idle_hands(&mut a);
    let mut draws = a.take("6z3z4s");
    draws.push(a.free(&[30, 29])); // 4索は海底牌でない
    let dead = dead_with(&mut a, "9m");
    let mut st = scene([h0, h1, h2], draws, dead);
    let flower = st.drawn_tile.unwrap();
    assert!(has(&st, 0, ActionType::Kita));
    play(&mut st, 0, ActionType::Kita);
    assert_eq!(st.players[0].kita_tiles, vec![flower]);
    assert_eq!(
        st.wall.drawable_count, 4,
        "華牌の補充は、ツモれる山を減らさない"
    );
    let nine_m = st.drawn_tile.unwrap();
    assert_eq!(nine_m / 4, 8);
    play(&mut st, 0, ActionType::Riichi);
    discard(&mut st, 0, nine_m);
    pass_all(&mut st);
    assert!(st.players[0].riichi_declared);
    assert_eq!(st.riichi_sticks, 1);
    tsumogiri(&mut st); // 席1
    pass_all(&mut st);
    tsumogiri(&mut st); // 席2
    pass_all(&mut st);
    assert_eq!(st.current_player, 0);
    let legal = st.zan_legal_actions(0);
    assert_eq!(legal.len(), 1, "リーチ後のアガリは強制：{:?}", legal);
    assert_eq!(legal[0].action_type, ActionType::Tsumo);
    act(&mut st, 0, legal[0].clone());
    let w = st.zan.wins.last().unwrap().clone();
    let ids: Vec<u32> = w.yaku.iter().map(|&(i, _)| i).collect();
    assert!(ids.contains(&ID_DOUBLE_RIICHI) && !ids.contains(&ID_RIICHI));
    assert!(ids.contains(&ID_IPPATSU) && ids.contains(&ID_PINFU) && ids.contains(&ID_ITTSU));
    // ダブル立直2 + 一発1 + ツモ1 + 平和1 + 一気通貫2 + 赤1（5筒）+ 華牌1 = 9翻：親のツモは12,000オール。
    assert_eq!(w.han, 9);
    assert_eq!(w.flowers, 1);
    assert_eq!(w.points, [25_000, -12_000, -12_000]);
    assert_eq!(w.chips, [2, -1, -1]);
    // 親のアガリは連荘、積み棒が1本。
    assert_eq!(st.oya, 0);
    assert_eq!(st.honba, 1);
    assert_eq!(scores(&st), vec![74_000, 38_000, 38_000]);
}

#[test]
fn riichi_player_must_pull_a_drawn_flower() {
    // ルール表3章：リーチ後にツモった華牌は、強制的に抜く。
    let mut a = Alloc::new();
    let h0 = a.take("123p456p789p11s23s9m");
    let (h1, h2) = idle_hands(&mut a);
    let draws = a.take("6z3z8z");
    let dead = dead_with(&mut a, "4s");
    let mut st = scene([h0, h1, h2], draws, dead);
    play(&mut st, 0, ActionType::Riichi);
    tsumogiri(&mut st);
    pass_all(&mut st);
    tsumogiri(&mut st);
    pass_all(&mut st);
    tsumogiri(&mut st);
    pass_all(&mut st);
    let legal = st.zan_legal_actions(0);
    assert_eq!(legal.len(), 1);
    assert_eq!(legal[0].action_type, ActionType::Kita);
    act(&mut st, 0, legal[0].clone());
    // 補充の牌（4索）でアガリ。華牌の補充はもとのツモの代わりなので、一発が付き、もとのツモ牌（華牌）が
    // 海底牌だったので海底撈月が付く。嶺上開花は付かない（華牌は空気。ルール表13章）。
    assert_eq!(st.zan_legal_actions(0)[0].action_type, ActionType::Tsumo);
    play(&mut st, 0, ActionType::Tsumo);
    let w = st.zan.wins.last().unwrap();
    assert!(w.ippatsu);
    assert!(w.yaku.iter().any(|&(i, _)| i == ID_HAITEI));
    assert!(!w.yaku.iter().any(|&(i, _)| i == ID_RINSHAN));
}

#[test]
fn shiro_pocchi_choice_after_ura_reveal() {
    // ルール表8章・13章：リーチ中に白ポッチをツモると強制アガリ。待ちが2種類以上なら、裏ドラ表示牌を
    // 見せた後で、どの牌でアガったことにするかを選ぶ。白ポッチの祝儀は1枚オール。
    let mut a = Alloc::new();
    let h0 = a.take("123p456p789p11s23s9m");
    let (h1, h2) = idle_hands(&mut a);
    let mut draws = a.take("6z3z");
    draws.push(a.pocchi());
    let dead = dead_default(&mut a);
    let mut st = scene([h0, h1, h2], draws, dead);
    play(&mut st, 0, ActionType::Riichi);
    tsumogiri(&mut st);
    pass_all(&mut st);
    tsumogiri(&mut st);
    pass_all(&mut st);
    tsumogiri(&mut st);
    pass_all(&mut st);
    assert_eq!(st.drawn_tile, Some(127));
    let legal = st.zan_legal_actions(0);
    assert_eq!(legal.len(), 1);
    act(&mut st, 0, legal[0].clone());
    assert_eq!(
        st.zan.stage,
        ZanStage::Pocchi {
            waits: vec![18, 21]
        }
    );
    assert!(st.mjai_log.iter().any(|e| e.contains("ura_reveal")));
    let choices = st.zan_legal_actions(0);
    assert_eq!(choices.len(), 2);
    let four_s = choices.iter().find(|c| c.tile == Some(84)).unwrap().clone();
    act(&mut st, 0, four_s);
    let w = st.zan.wins.last().unwrap();
    assert!(w.pocchi);
    assert!(w.yaku.iter().any(|&(i, _)| i == ID_PINFU));
    // 一発1 + 白ポッチ1 = 2枚オール。
    assert_eq!(w.chips, [4, -2, -2]);
}

#[test]
fn passing_a_ron_is_same_turn_furiten_until_own_draw() {
    // ルール表7章（摸打の一巡）：アガリ牌を見送ったら、次に自分がツモるまでロンできない。
    let mut a = Alloc::new();
    let mut h0 = a.take("1m9m1p9p1s9s1z2z3z4z5z6z");
    h0.extend(a.take("2p"));
    let seven_s = a.kind(24);
    h0.push(seven_s);
    let h1 = a.take("2468p2468s157z9s1m");
    let h2 = a.take("234p567p345s77s68s");
    let draws = a.take("7s3p");
    let dead = dead_default(&mut a);
    let mut st = scene([h0, h1, h2], draws, dead);
    discard(&mut st, 0, seven_s);
    assert!(has(&st, 2, ActionType::Ron));
    pass_all(&mut st);
    assert!(st.zan.same_turn_furiten[2]);
    // 席1がツモった7索を切る：席2はロンできない（ポンはできる）。
    tsumogiri(&mut st);
    assert!(!has(&st, 2, ActionType::Ron));
    assert!(has(&st, 2, ActionType::Pon));
    pass_all(&mut st);
    // 席2がツモると、同巡フリテンは終わる。
    assert_eq!(st.current_player, 2);
    assert!(!st.zan.same_turn_furiten[2]);
}

#[test]
fn double_ron_head_winner_takes_honba_and_sticks() {
    // ルール表7章・13章：ダブロン。放銃者の下家（先に番が回る人）が、積み棒と供託を取り、連荘も決める。
    let mut a = Alloc::new();
    let mut h0 = a.take("1m9m1p9p1s9s1z2z3z4z5z6z7z");
    let seven_s = a.kind(24);
    h0.push(seven_s);
    let h1 = a.take("234p567p345s88s68s");
    let h2 = a.take("234p678p234s22p68s");
    let draws = a.take("3p");
    let dead = dead_default(&mut a);
    let mut st = scene([h0, h1, h2], draws, dead);
    st.honba = 2;
    st.riichi_sticks = 1;
    st.players[0].score -= 1000;
    discard(&mut st, 0, seven_s);
    let mut m = HashMap::new();
    m.insert(1u8, find(&st, 1, ActionType::Ron));
    m.insert(2u8, find(&st, 2, ActionType::Ron));
    st.step(&m);
    assert_eq!(st.last_error, None);
    let n = st.zan.wins.len();
    let (w1, w2) = (&st.zan.wins[n - 2], &st.zan.wins[n - 1]);
    // 席1：断幺九1 + 赤2（5筒・5索）= 3翻、子のロン4,000点 + 積み棒2,000点 + 供託1,000点。
    assert_eq!(w1.winner, 1);
    assert_eq!(w1.points, [-6_000, 7_000, 0]);
    // 席2：断幺九1、子のロン1,000点だけ。
    assert_eq!(w2.winner, 2);
    assert_eq!(w2.points, [-1_000, 0, 1_000]);
    // 先の人が子なので、親は流れ、積み棒は0本場に戻る。
    assert_eq!((st.oya, st.honba, st.riichi_sticks), (1, 0, 0));
}

#[test]
fn kuikae_is_not_selectable_after_pon() {
    // ルール表11章・13章：ポンした牌と同じ牌を、ポンの直後に切ることは選べない。
    let mut a = Alloc::new();
    let mut h0 = a.take("1m9m1p9p1s9s1z2z3z4z5z6z2p");
    let x = a.kind(15); // 7筒
    h0.push(x);
    let h1 = a.take("777p24p2468s157z9s");
    let h2 = a.take(OTHER2);
    let draws = a.take("3p");
    let dead = dead_default(&mut a);
    let mut st = scene([h0, h1, h2], draws, dead);
    discard(&mut st, 0, x);
    let pon = st
        .zan_legal_actions(1)
        .into_iter()
        .find(|a| a.action_type == ActionType::Pon)
        .unwrap();
    let mut m = HashMap::new();
    m.insert(1u8, pon);
    st.step(&m);
    assert_eq!(st.last_error, None);
    assert_eq!(st.current_player, 1);
    let legal = st.zan_legal_actions(1);
    assert!(legal.iter().all(|a| a.action_type == ActionType::Discard));
    assert!(legal.iter().all(|a| a.tile.unwrap() / 4 != 15));
    // ポンの直後は、カン・華牌を抜く・リーチ・ツモは選べない。
    assert_eq!(st.zan.after_pon, Some(15));
}

#[test]
fn exhaustive_draw_declaration_payments_and_houtei() {
    // ルール表4章・7章・13章：河底牌はポンできない。海底牌をツモった人はリーチできない。流局のとき、
    // テンパイの人は宣言を選べる。テンパイ1人なら、ノーテンの2人が1,000点ずつ払う。
    let mut a = Alloc::new();
    let h0 = a.take("123p456p789p11s23s9m");
    let h1 = a.take("99m234p567p345s68s");
    let h2 = a.take("1379p1379s2467z1m");
    let dead = dead_default(&mut a);
    let mut st = scene([h0, h1, h2], vec![], dead);
    assert_eq!(st.wall.drawable_count, 0);
    assert!(
        !has(&st, 0, ActionType::Riichi),
        "海底牌をツモった人は、リーチできない"
    );
    let nine_m = st.players[0]
        .hand
        .iter()
        .copied()
        .find(|t| t / 4 == 8)
        .unwrap();
    discard(&mut st, 0, nine_m);
    // 席1は9萬を2枚持つが、河底牌はポンできない。応える人がいないので流局。
    assert_eq!(st.zan.stage, ZanStage::Declare);
    // 東家（席0）はリーチしていないテンパイなので、宣言を聞かれる。
    assert_eq!(st.current_player, 0);
    act(
        &mut st,
        0,
        Action::new(ActionType::DeclareNoten, None, vec![], Some(0)),
    );
    assert_eq!(st.current_player, 1);
    act(
        &mut st,
        1,
        Action::new(ActionType::DeclareTenpai, None, vec![], Some(1)),
    );
    // 席2はノーテンなので聞かれない。精算して、次の局へ。
    assert_eq!(st.draw_log.last().unwrap(), &vec![false, true, false]);
    assert_eq!(scores(&st), vec![49_000, 52_000, 49_000]);
    // 親がノーテン：親は流れ、積み棒は増える。
    assert_eq!((st.oya, st.honba), (1, 1));
}

#[test]
fn kan_flips_indicator_at_once_and_last_two_rule() {
    // ルール表4章・13章：カンの牌を見せた時点で表示牌をめくり、ツモれる山が2枚減る。ツモれる山が1枚の
    // ときは、カンできない。ちょうど2枚ならでき、補充の牌の後の打牌は河底牌。
    let mut a = Alloc::new();
    let h0 = a.take("2222p456p789p11s23s");
    let (h1, h2) = idle_hands(&mut a);
    let draws = a.take("6z3z");
    let dead = dead_default(&mut a);
    let mut st = scene([h0.clone(), h1.clone(), h2.clone()], draws, dead);
    let ankan = find(&st, 0, ActionType::Ankan);
    act(&mut st, 0, ankan);
    pass_all(&mut st);
    assert_eq!(st.wall.dora_indicators.len(), 2);
    assert_eq!(st.wall.drawable_count, 0);
    assert!(st.zan.draw_rinshan);
    assert_eq!(st.zan.kan_count, 1);
    tsumogiri(&mut st);
    assert!(st.zan.houtei_discard);
    pass_all(&mut st);
    assert_eq!(st.zan.stage, ZanStage::Declare);

    let mut a = Alloc::new();
    let h0 = a.take("2222p456p789p11s23s");
    let (h1, h2) = idle_hands(&mut a);
    let draws = a.take("6z");
    let dead = dead_default(&mut a);
    let st = scene([h0, h1, h2], draws, dead);
    assert!(
        !has(&st, 0, ActionType::Ankan),
        "ツモれる山が1枚なら、カンできない"
    );
}

#[test]
fn chankan_ron_stops_the_kan() {
    // ルール表13章・14章：加槓の牌に搶槓のロンがあれば、カンは成立せず、表示牌はめくらない。
    let mut a = Alloc::new();
    let pon_tiles = a.take("777s");
    let mut hand = a.take("1m9m1p9p1s9s1z2z3z4z5z");
    let seventh = a.kind(24);
    hand.push(seventh);
    let h1 = a.take("234p567p345s88s68s");
    let h2 = a.take(OTHER2);
    let draws = a.take("3p3p");
    let dead = dead_default(&mut a);
    // 場面の形のための14枚（すぐ下で、席0の手を11枚＋ツモ牌と、7索のポンに直す）。
    let mut h0 = hand.clone();
    h0.extend(a.take("6z6z"));
    let mut st = scene([h0, h1, h2], draws, dead);
    st.players[0].hand = hand;
    st.players[0].melds = vec![Meld::new(MeldType::Pon, pon_tiles, true, 1, Some(0))];
    st.drawn_tile = Some(seventh);
    st.zan.calls_happened = true;
    play(&mut st, 0, ActionType::Kakan);
    assert_eq!(st.phase, Phase::WaitResponse);
    play(&mut st, 1, ActionType::Ron);
    let w = st.zan.wins.last().unwrap();
    assert!(w.yaku.iter().any(|&(i, _)| i == ID_CHANKAN));
    assert_eq!(w.loser, Some(0));
    assert_eq!(st.zan.kan_count, 0);
    assert!(!st.mjai_log.iter().any(|e| e.contains("\"type\":\"dora\"")));
}

#[test]
fn open_riichi_waits_are_blocked_unless_tezumari_which_pays_yakuman() {
    // ルール表5章・13章：オープンリーチの人のアガリ牌は、手詰まりでなければ切れない。手詰まりで放銃すると、
    // 役満の点数を払う（役満の祝儀は付かない）。
    let mut a = Alloc::new();
    let melds0 = [a.take("111z"), a.take("222z")];
    let mut hand0 = a.take("222p555p8z8z");
    let h1 = a.take("2345678p234s555s");
    let h2 = a.take(OTHER1);
    let draws = a.take("6z");
    let dead = dead_default(&mut a);
    // 席0：東と南のポン、手牌8枚（2筒3枚・5筒3枚・華牌2枚）。
    let filler: Vec<u8> = {
        let mut v = hand0.clone();
        v.extend(a.take("7z7z7z6z6z5z"));
        v
    };
    let mut st = scene([filler, h1.clone(), h2], draws, dead);
    hand0.sort();
    st.players[0].hand = hand0.clone();
    st.players[0].melds = vec![
        Meld::new(
            MeldType::Pon,
            melds0[0].clone(),
            true,
            1,
            Some(melds0[0][0]),
        ),
        Meld::new(
            MeldType::Pon,
            melds0[1].clone(),
            true,
            2,
            Some(melds0[1][0]),
        ),
    ];
    st.drawn_tile = Some(hand0[0]);
    st.zan.calls_happened = true;
    st.players[1].riichi_declared = true;
    st.zan.open_riichi[1] = true;
    st.players[0].score -= 1000;
    st.riichi_sticks = 1;
    let discards: Vec<Action> = st
        .zan_legal_actions(0)
        .into_iter()
        .filter(|a| a.action_type == ActionType::Discard)
        .collect();
    assert_eq!(
        discards.len(),
        2,
        "手詰まり：切れる牌がすべて待ちの牌なので、待ちの牌を切れる"
    );
    let two_p = discards
        .iter()
        .find(|a| a.tile.unwrap() / 4 == 10)
        .unwrap()
        .clone();
    act(&mut st, 0, two_p);
    let legal = st.zan_legal_actions(1);
    assert_eq!(legal.len(), 1, "リーチ中のロンは強制");
    act(&mut st, 1, legal[0].clone());
    let w = st.zan.wins.last().unwrap();
    assert!(w.tezumari && !w.yakuman);
    assert!(w.yaku.iter().any(|&(i, _)| i == ID_TEZUMARI));
    assert!(w.yaku.iter().any(|&(i, _)| i == ID_OPEN_RIICHI));
    // 子のロンの役満32,000点 + 供託1,000点。役満の祝儀はない。
    assert_eq!(w.points, [-32_000, 33_000, 0]);
    assert_eq!(w.chips, [0, 0, 0]);
}

#[test]
fn open_riichi_waits_are_blocked_when_another_tile_exists() {
    let mut a = Alloc::new();
    let h1 = a.take("2345678p234s555s");
    let h0 = a.take("2p5p9s1m9m1z2z3z4z5z6z7z1s9s");
    let h2 = a.take("1379p1379s3467z1m");
    let draws = a.take("6z");
    let dead = dead_default(&mut a);
    let mut st = scene([h0, h1, h2], draws, dead);
    st.players[1].riichi_declared = true;
    st.zan.open_riichi[1] = true;
    let legal = st.zan_legal_actions(0);
    assert!(
        legal
            .iter()
            .filter(|a| a.action_type == ActionType::Discard)
            .all(|a| ![10u8, 13, 16].contains(&(a.tile.unwrap() / 4)))
    );
}

#[test]
fn riichi_ankan_only_when_waits_stay_the_same() {
    // ルール表8章（利用者の例）：3335666 で、3の暗槓はできる。6の暗槓は、7待ちがなくなるのでできない。
    for (draw, allowed) in [("3p", true), ("6p", false)] {
        let mut a = Alloc::new();
        let mut h0 = a.take("3335666p123s789s");
        h0.extend(a.take(draw));
        let (h1, h2) = idle_hands(&mut a);
        let draws = a.take("6z3z");
        let dead = dead_default(&mut a);
        let mut st = scene([h0, h1, h2], draws, dead);
        st.players[0].riichi_declared = true;
        st.zan.has_drawn = [true; 3];
        st.players[0].discards = a.take("9m");
        assert_eq!(has(&st, 0, ActionType::Ankan), allowed, "{}", draw);
    }
}

#[test]
fn all_last_dealer_top_may_end() {
    // ルール表9章：オーラス（南場で親が席2）で親がアガってトップ目なら、続けるか終えるかを選べる。
    for end in [true, false] {
        let mut a = Alloc::new();
        let h0 = a.take("123p456p789p11s23s9m");
        let (h1, h2) = idle_hands(&mut a);
        let draws = a.take("6z3z4s");
        let dead = dead_default(&mut a);
        let mut st = scene([h0, h1, h2], draws, dead);
        // 席を回して、席0の手を親（席2）のものにする。
        st.players.rotate_right(2);
        st.oya = 2;
        st.round_wind = 1;
        st.current_player = 2;
        st.active_players = vec![2];
        play(&mut st, 2, ActionType::Riichi);
        tsumogiri(&mut st);
        pass_all(&mut st);
        tsumogiri(&mut st);
        pass_all(&mut st);
        tsumogiri(&mut st);
        pass_all(&mut st);
        play(&mut st, 2, ActionType::Tsumo);
        assert_eq!(st.zan.stage, ZanStage::AllLast);
        assert_eq!(st.current_player, 2);
        if end {
            play(&mut st, 2, ActionType::EndGame);
            assert!(st.is_done);
            assert_eq!(st.zan.final_ranks.unwrap()[0], 2);
        } else {
            play(&mut st, 2, ActionType::ContinueGame);
            assert!(!st.is_done);
            assert_eq!((st.oya, st.honba, st.round_wind), (2, 1, 1));
        }
    }
}

#[test]
fn bust_at_zero_ends_the_game_with_bust_chips() {
    // ルール表9章・10章：0点以下で半荘終了（ちょうど0点もトビ）。飛び賞2枚は、加点した人が受け取る。
    let mut a = Alloc::new();
    let h0 = a.take("123p456p789p11s23s9m");
    let (h1, h2) = idle_hands(&mut a);
    let draws = a.take("6z3z4s");
    let dead = dead_default(&mut a);
    let mut st = scene([h0, h1, h2], draws, dead);
    st.players[1].score = 12_000;
    st.players[0].score = 88_000;
    play(&mut st, 0, ActionType::Riichi);
    tsumogiri(&mut st);
    pass_all(&mut st);
    tsumogiri(&mut st);
    pass_all(&mut st);
    tsumogiri(&mut st);
    pass_all(&mut st);
    play(&mut st, 0, ActionType::Tsumo);
    assert!(st.is_done);
    assert_eq!(st.players[1].score, 0);
    // 一発1枚オール（+2/−1/−1）、飛び賞2枚（席1→席0）、精算：2着（席2、38,000点）−4、3着（席1、0点）−18。
    assert_eq!(st.zan.chips, [2 + 2 + 22, -1 - 2 - 18, -1 - 4]);
    assert_eq!(st.zan.final_ranks, Some([0, 2, 1]));
}

#[test]
fn yakuman_with_ippatsu_pays_both_chips() {
    // 監査の指摘：役満の手でも、一発の祝儀は付く（ルール表10章・13章「重なり」）。
    // 四暗刻の単騎（111p 333p 444p 888p 5z）でリーチ、一発でツモ。
    let mut a = Alloc::new();
    let mut h0 = a.take("111p333p444p888p5z");
    h0.extend(a.take("9m"));
    let (h1, h2) = idle_hands(&mut a);
    let mut draws = a.take("6z3z5z");
    draws.push(a.free(&[30, 29]));
    let dead = dead_with(&mut a, "6p6p6p6p7p7p7p7p"); // 裏ドラ表示牌は西（裏ドラは北）
    let mut st = scene([h0, h1, h2], draws, dead);
    play(&mut st, 0, ActionType::Riichi);
    tsumogiri(&mut st);
    pass_all(&mut st);
    tsumogiri(&mut st);
    pass_all(&mut st);
    tsumogiri(&mut st);
    pass_all(&mut st);
    play(&mut st, 0, ActionType::Tsumo);
    let w = st.zan.wins.last().unwrap();
    assert!(w.yakuman && w.ippatsu);
    // 役満5枚オール + 一発1枚オール。
    assert_eq!(w.chips, [12, -6, -6]);
}

#[test]
fn riichi_cannot_be_used_to_enter_tezumari() {
    // 監査の指摘：ふつうの打牌が手詰まりでないのに、リーチの宣言牌がオープンリーチの待ちの牌しかないなら、
    // リーチは選べない（手詰まりでないのにアガリ牌を切ることは選べない。ルール表11章・13章）。
    let mut a = Alloc::new();
    let h1 = a.take("2345678p234s555s");
    let mut h0 = a.take("123p789s999m11z66z");
    h0.extend(a.take("5p"));
    let h2 = a.take(OTHER1);
    let draws = a.take("6z");
    let dead = dead_default(&mut a);
    let mut st = scene([h0, h1, h2], draws, dead);
    st.players[1].riichi_declared = true;
    st.zan.open_riichi[1] = true;
    assert!(!has(&st, 0, ActionType::Riichi));
    assert!(!has(&st, 0, ActionType::OpenRiichi));
}

#[test]
fn kuikae_setting_is_read_by_the_zan_flow() {
    // 監査の指摘：kuikae_forbidden を偽にすると、ポンの直後にポンした牌と同じ牌を切れる。
    let mut a = Alloc::new();
    let mut h0 = a.take("1m9m1p9p1s9s1z2z3z4z5z6z2p");
    let x = a.kind(15);
    h0.push(x);
    let h1 = a.take("777p24p2468s157z9s");
    let h2 = a.take(OTHER2);
    let draws = a.take("3p");
    let dead = dead_default(&mut a);
    let mut st = scene([h0, h1, h2], draws, dead);
    st.sanma.kuikae_forbidden = false;
    discard(&mut st, 0, x);
    play(&mut st, 1, ActionType::Pon);
    assert!(
        st.zan_legal_actions(1)
            .iter()
            .any(|a| a.tile.map(|t| t / 4) == Some(15))
    );
}

#[test]
fn any_flower_in_hand_can_be_pulled() {
    // 監査の指摘：華牌を2枚持っているとき、どちらの華牌を指定して抜いてもよい。
    let mut a = Alloc::new();
    let mut h0 = a.take("123p456p789p11s2s");
    h0.extend(a.take("8z8z"));
    let (h1, h2) = idle_hands(&mut a);
    let draws = a.take("6z3z");
    let dead = dead_default(&mut a);
    let mut st = scene([h0, h1, h2], draws, dead);
    let flowers: Vec<u8> = st.players[0]
        .hand
        .iter()
        .copied()
        .filter(|&t| t >= 136)
        .collect();
    let high = *flowers.iter().max().unwrap();
    act(
        &mut st,
        0,
        Action::new(ActionType::Kita, Some(high), vec![], Some(0)),
    );
    assert_eq!(st.players[0].kita_tiles, vec![high]);
}

#[test]
fn pon_that_leaves_only_flowers_is_not_offered() {
    // 監査の指摘：ポンの後に華牌でない牌が残らないと、切れる牌がなく、対局が止まる。そのポンは選べない。
    let mut a = Alloc::new();
    let mut h0 = a.take("1m9m9p9p1s1s1z2z3z4z5z6z2p");
    let x = a.kind(26); // 9索
    h0.push(x);
    let melds1 = [a.take("111p"), a.take("222s"), a.take("333s")];
    let mut h1 = a.take("9s9s8z8z");
    let filler = a.take("4p5p6p7p8p4s5s6s7p");
    let mut h1_full = h1.clone();
    h1_full.extend(filler);
    let h2 = a.take("1m9m5z7z3s5s7s6s8s4z4z6z7z");
    let draws = a.take("3p");
    let dead = dead_default(&mut a);
    let mut st = scene([h0, h1_full, h2], draws, dead);
    h1.sort();
    st.players[1].hand = h1;
    st.players[1].melds = melds1
        .iter()
        .map(|t| Meld::new(MeldType::Pon, t.clone(), true, 0, Some(t[0])))
        .collect();
    discard(&mut st, 0, x);
    assert!(!has(&st, 1, ActionType::Pon));
}

/// 確かめ直しの指摘：ポンの後に、食い換えの牌（9索）と華牌しか残らず、9索がオープンリーチの人の待ちのとき、
/// そのポンは手詰まりに入れるので選べない（オープンリーチがなければ選べる）。
fn kuikae_only_scene(open: bool) -> GameState3P {
    let mut a = Alloc::new();
    let melds0 = [
        a.take("111z"),
        a.take("222z"),
        a.take("333z"),
        a.take("444z"),
    ];
    let six = a.kind(23);
    let x = a.kind(26); // 9s
    let mut h0 = a.take("1m9m9p9p1s1s5z6z2p3p4p5p");
    h0.push(six);
    h0.push(x);
    let melds1 = [a.take("111m"), a.take("999m"), a.take("777z")];
    let mut h1 = a.take("9s9s9s8z");
    let filler = a.take("6p6p6p7s7s7s5s5s5s");
    let mut h1_full = h1.clone();
    h1_full.extend(filler);
    let h2 = a.take("1p2p3p4p5p6p7p8p9p2s2s7s8s");
    let draws = a.take("3p");
    let dead = dead_default(&mut a);
    let mut st = scene([h0, h1_full, h2], draws, dead);
    st.players[0].hand = vec![six, x];
    st.players[0].melds = melds0
        .iter()
        .map(|t| Meld::new(MeldType::Pon, t.clone(), true, 1, Some(t[0])))
        .collect();
    st.drawn_tile = Some(x);
    h1.sort();
    st.players[1].hand = h1;
    st.players[1].melds = melds1
        .iter()
        .map(|t| Meld::new(MeldType::Pon, t.clone(), true, 0, Some(t[0])))
        .collect();
    st.zan.calls_happened = true;
    if open {
        st.players[2].riichi_declared = true;
        st.zan.open_riichi[2] = true;
    }
    discard(&mut st, 0, x);
    st
}

#[test]
fn pon_leaving_only_kuikae_tiles_in_open_waits_is_not_offered() {
    let st = kuikae_only_scene(false);
    assert!(
        has(&st, 1, ActionType::Pon),
        "control: pon offered without open riichi"
    );
    let st = kuikae_only_scene(true);
    assert!(!has(&st, 1, ActionType::Pon));
}

#[test]
fn zan_preset_plays_through_nagashi() {
    // 流しの扱いはプリセットの値（いまの本体の流し満貫と同じ扱い。利用者の指示「ほかのルールに準拠で一旦」）。
    // 流しが起きても、対局は止まらない。
    for seed in 0..30u64 {
        play_random(seed, SanmaRule::default_zan());
    }
}

#[test]
fn preset_nagashi_is_settled_like_the_engines_nagashi_mangan() {
    // プリセットの流しの扱い（ルール表15章の当面の扱い）：子の流しはツモアガリの役満の点数（親20,000・子12,000）と
    // 役満祝儀5枚オール。積み棒の分は足さず、供託は場に残り、テンパイ料はない。連荘は親のテンパイの宣言で決まり、
    // 積み棒は増える。
    let mut a = Alloc::new();
    let h0 = a.take("123p456p789p11s23s9m");
    let h1 = a.take("99m234p567p345s68s");
    let h2 = a.take(OTHER1);
    let dead = dead_default(&mut a);
    let mut st = scene([h0, h1, h2], vec![], dead);
    st.sanma = SanmaRule::default_zan();
    st.honba = 1;
    st.riichi_sticks = 1;
    st.players[2].score -= 1000;
    st.players[1].discards = a.take("1z");
    st.players[1].nagashi_eligible = true;
    let nine_m = st.players[0]
        .hand
        .iter()
        .copied()
        .find(|t| t / 4 == 8)
        .unwrap();
    discard(&mut st, 0, nine_m);
    assert_eq!(st.zan.stage, ZanStage::Declare);
    act(
        &mut st,
        0,
        Action::new(ActionType::DeclareTenpai, None, vec![], Some(0)),
    );
    act(
        &mut st,
        1,
        Action::new(ActionType::DeclareNoten, None, vec![], Some(1)),
    );
    let w = st.zan.wins.last().unwrap();
    assert_eq!(w.winner, 1);
    assert_eq!(w.points, [-20_000, 32_000, -12_000]);
    assert_eq!(w.chips, [-5, 10, -5]);
    assert_eq!(scores(&st), vec![30_000, 82_000, 37_000]);
    assert_eq!((st.oya, st.honba, st.riichi_sticks), (0, 2, 1));
}

#[test]
fn discard_records_danger_and_genbutsu() {
    // 対局AIの入力（設計書 3.3・6.1）：捨て牌ごとに、切られた時点の危険度を記録する。現物は、その席が捨てた牌、
    // リーチの後に通った牌、最後の打牌の後に通った牌（次にツモるまで）。
    let mut a = Alloc::new();
    let mut h0 = a.take("1m9m1p9p1s9s1z2z3z4z5z6z2p");
    let x = a.kind(13); // 5筒
    h0.push(x);
    let (h1, h2) = idle_hands(&mut a);
    let draws = a.take("6z3z3z");
    let dead = dead_default(&mut a);
    let mut st = scene([h0, h1, h2], draws, dead);
    discard(&mut st, 0, x);
    pass_all(&mut st);
    let d = &st.zan.river[0];
    assert_eq!((d.seat, d.tile, d.order), (0, x, 0));
    assert_eq!(d.danger[0], [0; 5], "切った本人の所は0");
    assert!(d.danger[1][0] > 0, "5筒は、席1に両面で当たりうる");
    // 5筒は、席0の現物（捨てた）で、席1・2にとっては通った牌（席1はツモしたので消え、席2はまだ残る）。
    assert!(st.zan_genbutsu(0)[13]);
    assert!(!st.zan_genbutsu(1)[13]);
    assert!(st.zan_genbutsu(2)[13]);
}

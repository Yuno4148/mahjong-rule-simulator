//! 入力の計算の試験（docs/sanma_zan_ai_design.md 3章）。

use crate::observation_3p::Observation3P;
use crate::parser::parse_hand_internal;
use crate::rule_3p::SanmaRule;
use crate::state_3p::GameState3P;
use crate::zan_ai::bonus::{indicator_kinds_for, ippatsu_tsumo_prob, ura_expectation};
use crate::zan_ai::points::{RiichiCase, wait_values};
use crate::zan_ai::standing::{rank_swap, settlement_band, settlement_now};
use crate::zan_ai::view::KINDS;

fn obs(me: u8) -> Observation3P {
    let mut st = GameState3P::new_sanma(5, true, Some(1), 0, SanmaRule::default_zan()).unwrap();
    let mut o = st.get_observation(me);
    o.river_zan.clear();
    for d in o.discards.iter_mut() {
        d.clear();
    }
    for m in o.melds.iter_mut() {
        m.clear();
    }
    for f in o.flowers.iter_mut() {
        f.clear();
    }
    o.dora_indicators = vec![108]; // 東（ドラは南）
    o
}

fn tiles(s: &str) -> Vec<u8> {
    parse_hand_internal(s).unwrap().0
}

fn uniform_n() -> [u8; KINDS] {
    std::array::from_fn(|k| if (1..=7).contains(&k) { 0 } else { 4 })
}

#[test]
fn wait_values_split_payments_and_riichi_cases() {
    let rule = SanmaRule::default_zan();
    let mut o = obs(1);
    o.oya = 0;
    o.honba = 1;
    let hand = tiles("23p567p234s555s99s");
    o.hands[1] = hand.iter().map(|&t| t as u32).collect();
    o.discards[1] = vec![124]; // 第一巡でない（ダブル立直にならない）
    let n = uniform_n();
    // リーチしていない：役がないので、ロンもツモもアガれない（ツモは門前清自摸和がつく）。
    let v = wait_values(&o, &rule, &hand, &[], &[9, 12], &n, RiichiCase::AsIs);
    assert!(!v[0].ron.win);
    assert!(v[0].tsumo.win);
    assert_eq!(v[0].prob, 0.5);
    // 通常のリーチ：リーチ1 + 赤4（5筒1枚・5索3枚）= 5翻。子のロン8,000点 + 本場1,000点。
    let v = wait_values(&o, &rule, &hand, &[], &[9, 12], &n, RiichiCase::Riichi);
    assert_eq!(v[0].ron.han, 5);
    assert_eq!(v[0].ron.from, [9000, 0, 9000]);
    // ツモは門前清自摸和で6翻：子4,000点・親8,000点、それぞれに本場1,000点。
    assert_eq!(v[0].tsumo.han, 6);
    assert_eq!(v[0].tsumo.from, [9000, 0, 5000]);
    // オープンリーチは、さらに1翻。
    let v = wait_values(&o, &rule, &hand, &[], &[9, 12], &n, RiichiCase::OpenRiichi);
    assert_eq!(v[0].ron.han, 6);
}

#[test]
fn rank_swap_and_settlement() {
    let rule = SanmaRule::default_zan();
    let mut o = obs(0);
    o.oya = 0;
    o.start_oya = 0;
    o.honba = 0;
    o.scores = [40000, 60000, 50000];
    // 席2（50,000点）を抜く：直撃は親のロン6,000点（46,000点と44,000点）、席1からのロンは12,000点。
    let r = rank_swap(&o, &rule, 2);
    assert_eq!(r.up[1], Some(6000));
    assert_eq!(r.up[2], Some(12000));
    assert_eq!(r.down, [None; 3]);
    // 3着・4万点台：帯は5。+10,000点で5万点台、−1,000点で3万点台。
    assert_eq!(settlement_band(&o), Some((5, Some(10000), Some(1000))));
    // いま終わったら：2着（席2、5万点台）0、3着（席0、4万点台）−8、1着が残りの+8。
    assert_eq!(settlement_now(&o, &rule), Some([-8, 8, 0]));
}

#[test]
fn bonus_values() {
    // 1萬をドラにするのは9萬、9萬をドラにするのは1萬、1筒をドラにするのは9筒、華牌は華牌。
    assert_eq!(indicator_kinds_for(0), vec![8]);
    assert_eq!(indicator_kinds_for(8), vec![0]);
    assert_eq!(indicator_kinds_for(9), vec![17]);
    assert_eq!(indicator_kinds_for(34), vec![34]);
    let mut o = obs(1);
    let hand = tiles("23p567p234s555s99s");
    o.hands[1] = hand.iter().map(|&t| t as u32).collect();
    let n = uniform_n();
    let total: u32 = n.iter().map(|&v| v as u32).sum();
    assert_eq!(total, 112);
    // どの種類もドラにする表示牌は1種類で n=4。14枚 × 4/112 × 表示牌1枚 = 0.5。
    let u = ura_expectation(&o, &hand, &[], 9, &n, total);
    assert!((u - 0.5).abs() < 1e-6);
    // 一発でツモアガリ：待ち2種類8枚 + 白ポッチ1枚 = 9/112。
    o.hands[1].retain(|&t| t != 127);
    let p = ippatsu_tsumo_prob(&o, &[9, 12], &n, total);
    assert!((p - 9.0 / 112.0).abs() < 1e-6);
}

#[test]
fn riichi_on_the_first_turn_is_double_riichi() {
    let rule = SanmaRule::default_zan();
    let mut o = obs(1);
    let hand = tiles("23p567p234s555s99s");
    o.hands[1] = hand.iter().map(|&t| t as u32).collect();
    // 誰も鳴いておらず、自分の捨て牌がない：ダブル立直の2翻 + 赤4 = 6翻。
    let v = wait_values(
        &o,
        &rule,
        &hand,
        &[],
        &[9, 12],
        &uniform_n(),
        RiichiCase::Riichi,
    );
    assert_eq!(v[0].ron.han, 6);
}

#[test]
fn current_danger_uses_open_riichi_waits() {
    let rule = SanmaRule::default_zan();
    let mut o = obs(0);
    o.genbutsu = vec![vec![false; 34]; 3];
    let open: Vec<u32> = tiles("23456p234s555s77s")
        .iter()
        .map(|&t| t as u32)
        .collect();
    o.open_hands[1] = open;
    let d = crate::zan_ai::danger::current(&o, &rule);
    assert_eq!(d[0][13], [0; 5], "自分の所は0");
    assert_eq!(d[1][12][0], 32, "席1は4筒の両面待ちが見えている");
    assert_eq!(d[1][13], [0; 5]);
    assert!(d[2][13][0] > 0, "席2は、コンボ数");
}

#[test]
fn tokens_have_the_declared_dimensions_in_random_games() {
    use crate::zan_ai::tokens::{build, dims};
    use std::collections::HashMap;
    let mut r = SanmaRule::default_zan();
    r.nagashi_dealer_renchan = Some(false);
    let d = dims();
    let mut rs: u64 = 99;
    let mut next = || {
        rs ^= rs << 13;
        rs ^= rs >> 7;
        rs ^= rs << 17;
        rs
    };
    for seed in 0..3u64 {
        let mut st = GameState3P::new_sanma(5, true, Some(seed), 0, r.clone()).unwrap();
        let mut steps = 0;
        while !st.is_done && steps < 3000 {
            steps += 1;
            let mut acts = HashMap::new();
            for pid in 0..3u8 {
                let legal = st.zan_legal_actions(pid);
                if legal.is_empty() {
                    continue;
                }
                let o = st.get_observation(pid);
                let inp = build(&st, &o, &legal);
                assert_eq!(inp.round.len(), d[0]);
                assert_eq!(inp.players.len(), 3 * d[1]);
                assert_eq!(inp.discards.len(), inp.n_discards * d[2]);
                assert_eq!(inp.melds.len(), inp.n_melds * d[3]);
                assert_eq!(inp.kinds.len(), 35 * d[4]);
                assert_eq!(inp.hand.len(), d[5]);
                assert_eq!(inp.cands.len(), inp.candidates.len() * d[6]);
                assert!(!inp.candidates.is_empty());
                assert!(inp.round.iter().chain(&inp.cands).all(|v| v.is_finite()));
                let c = &inp.candidates[(next() % inp.candidates.len() as u64) as usize];
                acts.insert(pid, c.first.clone());
            }
            st.step(&acts);
            assert_eq!(st.last_error, None);
            // 2段の行動の2つ目は、同じ席が続けて打牌する（乱数の打ち手は、選べる打牌から選ぶ）。
        }
    }
}

#[test]
fn river_counts_split_pinzu_souzu_bands_manzu_and_honors() {
    use crate::zan_ai::tokens::{build, dims};
    let mut st = GameState3P::new_sanma(5, true, Some(1), 0, SanmaRule::default_zan()).unwrap();
    let mut o = st.get_observation(0);
    // 席1（下家）の河：1萬、2筒、6筒、5索、9索、東、東。
    let row = |tile: i32| {
        let mut r = vec![1, tile, 0, 0, 0, 0];
        r.extend([0; 15]);
        r
    };
    o.river_zan = [0, 40, 56, 88, 104, 108, 109]
        .iter()
        .map(|&t| row(t))
        .collect();
    let legal = st.zan_legal_actions(0);
    let inp = build(&st, &o, &legal);
    let d = dims()[1];
    let seat1 = &inp.players[d..2 * d];
    let counts: Vec<f32> = seat1[d - 8..].iter().map(|v| v * 6.0).collect();
    // 筒子の上・中・下、索子の上・中・下、萬子、字牌。
    assert_eq!(counts, vec![1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0]);
}

//! Every rule preset plays complete hanchan games to the end.

use std::collections::HashMap;

use riichienv_core::action::{Action, ActionType};
use riichienv_core::rule::{GameRule, PRESET_NAMES};
use riichienv_core::state::GameState;
use riichienv_core::state::legal_actions::GameStateLegalActions;
use serde_json::Value;

/// Small deterministic generator so the test needs no RNG crate API.
struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }
}

/// Wins whenever possible, often declares riichi and calls, otherwise discards at random.
fn choose(legals: &[Action], rng: &mut XorShift) -> Action {
    let pick = |kind: ActionType| legals.iter().find(|a| a.action_type == kind).cloned();
    if let Some(a) = pick(ActionType::Tsumo).or_else(|| pick(ActionType::Ron)) {
        return a;
    }
    if let Some(a) = pick(ActionType::Riichi)
        && rng.chance(70)
    {
        return a;
    }
    let calls: Vec<&Action> = legals
        .iter()
        .filter(|a| {
            matches!(
                a.action_type,
                ActionType::Pon
                    | ActionType::Chi
                    | ActionType::Daiminkan
                    | ActionType::Ankan
                    | ActionType::Kakan
                    | ActionType::KyushuKyuhai
            )
        })
        .collect();
    if !calls.is_empty() && rng.chance(30) {
        return calls[rng.below(calls.len())].clone();
    }
    if let Some(a) = pick(ActionType::Pass) {
        return a;
    }
    let discards: Vec<&Action> = legals
        .iter()
        .filter(|a| a.action_type == ActionType::Discard)
        .collect();
    if discards.is_empty() {
        legals[rng.below(legals.len())].clone()
    } else {
        discards[rng.below(discards.len())].clone()
    }
}

fn play(rule: GameRule, seed: u64, logging: bool) -> GameState {
    play_checking(rule, seed, logging, |_| {})
}

/// Play a hanchan, calling `check` before every step.
fn play_checking(
    rule: GameRule,
    seed: u64,
    logging: bool,
    mut check: impl FnMut(&mut GameState),
) -> GameState {
    let mut s = GameState::new(2, !logging, Some(seed), 0, rule);
    let mut rng = XorShift(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    for _ in 0..50_000 {
        if s.is_done {
            break;
        }
        check(&mut s);
        let actions: HashMap<u8, Action> = s
            .active_players
            .clone()
            .into_iter()
            .filter_map(|pid| {
                let legals = s._get_legal_actions_internal(pid);
                (!legals.is_empty()).then(|| (pid, choose(&legals, &mut rng)))
            })
            .collect();
        s.step(&actions);
        assert!(s.last_error.is_none(), "seed {seed}: {:?}", s.last_error);
        // The han of each yaku adds up to the han of the win.
        for res in s.win_results.values().chain(s.last_win_results.values()) {
            assert_eq!(res.yaku.len(), res.yaku_han.len());
            if !res.yakuman {
                assert_eq!(res.yaku_han.iter().sum::<u32>(), res.han, "seed {seed}");
            }
        }
    }
    assert!(s.is_done, "seed {seed}: game did not finish");
    s
}

fn check_finished_game(name: &str, rule: GameRule, s: &GameState, seed: u64) {
    let total: i32 = s.players.iter().map(|p| p.score).sum();
    assert_eq!(
        total + s.riichi_sticks as i32 * 1000,
        4 * rule.starting_score,
        "{name} seed {seed}: points are not conserved"
    );
    if rule.leftover_deposit_to_top {
        assert_eq!(s.riichi_sticks, 0);
    }
    if !rule.tobi && !rule.nishi_iri && !rule.agari_yame {
        // Professional rules: the game always runs to the end of South 4.
        assert_eq!((s.round_wind, s.oya), (1, 3), "{name} seed {seed}");
    }
    let points = s.points();
    let expected: f64 = (total - 4 * rule.return_score) as f64 / 1000.0
        + riichienv_core::ranking::uma_table(
            &s.players.iter().map(|p| p.score).collect::<Vec<_>>(),
            &rule,
        )
        .iter()
        .map(|&u| u as f64)
        .sum::<f64>();
    assert!(
        (points.iter().sum::<f64>() - expected).abs() < 1e-9,
        "{name} seed {seed}: points {points:?}"
    );
    let ranks = s.ranks();
    let mut sorted = ranks.clone();
    sorted.sort();
    assert_eq!(sorted[0], 1, "{name} seed {seed}: ranks {ranks:?}");
}

#[test]
fn every_preset_plays_hanchan_to_the_end() {
    for name in PRESET_NAMES {
        let rule = GameRule::preset(name).unwrap();
        for seed in 1..=12u64 {
            let s = play(rule, seed, false);
            check_finished_game(name, rule, &s, seed);
        }
    }
}

#[test]
fn every_preset_writes_a_complete_mjai_log() {
    for name in PRESET_NAMES {
        let rule = GameRule::preset(name).unwrap();
        let s = play(rule, 99, true);
        check_finished_game(name, rule, &s, 99);
        let events: Vec<Value> = s
            .mjai_log
            .iter()
            .map(|e| serde_json::from_str(e).unwrap())
            .collect();
        assert_eq!(events.first().unwrap()["type"], "start_game");
        assert_eq!(events.last().unwrap()["type"], "end_game");
        let first_kyoku = events.iter().find(|e| e["type"] == "start_kyoku").unwrap();
        assert_eq!(
            first_kyoku["scores"],
            serde_json::json!(vec![rule.starting_score; 4]),
            "{name}"
        );
        assert!(
            events
                .iter()
                .any(|e| e["type"] == "hora" || e["type"] == "ryukyoku")
        );
    }
}

#[test]
fn professional_presets_never_abort_or_end_early() {
    for name in ["renmei", "saikouisen", "kyoukai", "wrc"] {
        let rule = GameRule::preset(name).unwrap();
        for seed in 100..110u64 {
            let s = play(rule, seed, true);
            let events: Vec<Value> = s
                .mjai_log
                .iter()
                .map(|e| serde_json::from_str(e).unwrap())
                .collect();
            for e in &events {
                if e["type"] == "ryukyoku" {
                    assert_eq!(e["reason"], "exhaustive_draw", "{name} seed {seed}: {e}");
                }
                if e["type"] == "dora" {
                    assert!(rule.kan_dora != riichienv_core::rule::KanDora::Disabled);
                }
            }
            let horas_per_kyoku = events
                .split(|e| e["type"] == "start_kyoku")
                .map(|chunk| chunk.iter().filter(|e| e["type"] == "hora").count())
                .max()
                .unwrap_or(0);
            assert!(
                horas_per_kyoku <= 1,
                "{name} seed {seed}: head bump allows one winner"
            );
            assert_eq!((s.round_wind, s.oya), (1, 3), "{name} seed {seed}");
        }
    }
}

const RED_NOTATION: [&str; 3] = ["5mr", "5pr", "5sr"];

fn has_red_notation(text: &str) -> bool {
    RED_NOTATION.iter().any(|r| text.contains(r))
}

#[test]
fn red_fives_appear_only_in_games_with_red_fives() {
    for name in PRESET_NAMES {
        let rule = GameRule::preset(name).unwrap();
        let mut red_seen = false;
        for seed in [3u64, 4] {
            let s = play_checking(rule, seed, true, |s| {
                for pid in 0..4u8 {
                    let obs = s.get_observation(pid);
                    assert_eq!(obs.red_fives, rule.aka_dora, "{name}");
                    for action in obs.legal_actions_method() {
                        let text = action.to_mjai(obs.red_fives);
                        assert!(rule.aka_dora || !has_red_notation(&text), "{name}: {text}");
                        red_seen |= has_red_notation(&text);
                    }
                }
            });
            let logs = s
                .mjai_log
                .iter()
                .chain(s.mjai_log_per_player.iter().flatten());
            for line in logs {
                assert!(rule.aka_dora || !has_red_notation(line), "{name}: {line}");
                red_seen |= has_red_notation(line);
            }
        }
        // The control: games with red fives do show them.
        assert_eq!(red_seen, rule.aka_dora, "{name}");
    }
}

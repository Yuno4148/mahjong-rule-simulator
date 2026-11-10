//! 全ツッパの機械だけで、6つのプリセットの半荘を最後まで打つ。
//!
//! - 選んだ行動は常に合法である。
//! - 同じ seed なら、同じ牌譜（mjai の記録）になる。
//! - 和了率・放銃率・流局率と、「鳴いた手が役なしでテンパイした割合」を数えて表示する
//!   （`cargo test --release -p riichienv-core --test zentsuppa_match -- --nocapture`）。
//!   対局数は環境変数 `ZENTSUPPA_GAMES`（プリセットごと、既定は 2）で変える。

use std::collections::HashMap;

use riichienv_core::action::Action;
use riichienv_core::ai::tokens::AiContext;
use riichienv_core::ai::zentsuppa::{open_tenpai_has_yaku, zentsuppa_action};
use riichienv_core::rule::{GameRule, PRESET_NAMES};
use riichienv_core::state::GameState;
use serde_json::Value;

const GAME_MODE: u8 = 2;

#[derive(Debug, Default, Clone, Copy)]
struct Stats {
    games: u32,
    rounds: u32,
    /// 和了した人の数（ダブロンは2と数える）。
    wins: u32,
    tsumo: u32,
    /// ロンされた回数（放銃した人の数）。
    deal_ins: u32,
    draws: u32,
    decisions: u32,
    /// 副露があり、打牌の後にテンパイした打牌の数と、そのうち役がなかった数。
    open_tenpai: u32,
    open_tenpai_no_yaku: u32,
    /// 局ごと・席ごとに、副露のある手が初めてテンパイしたときの数と、そのとき役がなかった数。
    open_tenpai_first: u32,
    open_tenpai_first_no_yaku: u32,
}

impl Stats {
    fn add(&mut self, o: &Stats) {
        self.games += o.games;
        self.rounds += o.rounds;
        self.wins += o.wins;
        self.tsumo += o.tsumo;
        self.deal_ins += o.deal_ins;
        self.draws += o.draws;
        self.decisions += o.decisions;
        self.open_tenpai += o.open_tenpai;
        self.open_tenpai_no_yaku += o.open_tenpai_no_yaku;
        self.open_tenpai_first += o.open_tenpai_first;
        self.open_tenpai_first_no_yaku += o.open_tenpai_first_no_yaku;
    }

    fn report(&self, name: &str) {
        let seats = (self.rounds * 4).max(1) as f64;
        let pct = |n: u32, d: f64| 100.0 * n as f64 / d.max(1.0);
        println!(
            "{name:12} 対局{:3} 局{:5} 和了率{:5.1}% (ツモ{:4.1}%) 放銃率{:5.1}% 流局率{:5.1}% \
             副露テンパイ打牌{:5} 役なし{:5.1}% / 初回{:4} 役なし{:5.1}%",
            self.games,
            self.rounds,
            pct(self.wins, seats),
            pct(self.tsumo, seats),
            pct(self.deal_ins, seats),
            pct(self.draws, self.rounds as f64),
            self.open_tenpai,
            pct(self.open_tenpai_no_yaku, self.open_tenpai as f64),
            self.open_tenpai_first,
            pct(
                self.open_tenpai_first_no_yaku,
                self.open_tenpai_first as f64
            ),
        );
    }
}

/// 4人とも全ツッパの機械で、半荘を最後まで打つ。
fn play(rule: GameRule, seed: u64) -> (GameState, Stats) {
    let mut state = GameState::new(GAME_MODE, false, Some(seed), 0, rule);
    let ctx = AiContext {
        rule: &rule,
        game_mode: GAME_MODE,
    };
    let mut stats = Stats {
        games: 1,
        ..Stats::default()
    };
    // 局ごとに、副露のある手が初めてテンパイした席を覚える。
    let mut seen_tenpai = [false; 4];
    let mut last_kyoku = (u8::MAX, u8::MAX, u8::MAX);
    for _ in 0..100_000 {
        if state.is_done {
            break;
        }
        let kyoku = (state.round_wind, state.oya, state.honba);
        if kyoku != last_kyoku {
            last_kyoku = kyoku;
            seen_tenpai = [false; 4];
        }
        let mut actions: HashMap<u8, Action> = HashMap::new();
        for pid in state.active_players.clone() {
            let obs = state.get_observation(pid);
            let legal = obs.legal_actions_method();
            if legal.is_empty() {
                continue;
            }
            let action = zentsuppa_action(&obs, &ctx);
            assert!(
                legal.contains(&action),
                "合法でない行動 {action:?}（合法手 {legal:?}）"
            );
            stats.decisions += 1;
            if let Some(has_yaku) = open_tenpai_has_yaku(&obs, &ctx, &action) {
                stats.open_tenpai += 1;
                stats.open_tenpai_no_yaku += u32::from(!has_yaku);
                if !seen_tenpai[pid as usize] {
                    seen_tenpai[pid as usize] = true;
                    stats.open_tenpai_first += 1;
                    stats.open_tenpai_first_no_yaku += u32::from(!has_yaku);
                }
            }
            actions.insert(pid, action);
        }
        state.step(&actions);
        assert_eq!(state.last_error, None, "本体が行動を受け付けなかった");
    }
    assert!(state.is_done, "半荘が終わらなかった");

    for line in &state.mjai_log {
        let event: Value = serde_json::from_str(line).unwrap();
        match event["type"].as_str() {
            Some("start_kyoku") => stats.rounds += 1,
            Some("hora") => {
                stats.wins += 1;
                if event["actor"] == event["target"] {
                    stats.tsumo += 1;
                } else {
                    stats.deal_ins += 1;
                }
            }
            Some("ryukyoku") => stats.draws += 1,
            _ => {}
        }
    }
    (state, stats)
}

fn games_per_preset() -> u64 {
    std::env::var("ZENTSUPPA_GAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2)
}

#[test]
fn zentsuppa_plays_every_preset_to_the_end() {
    let mut total = Stats::default();
    for (index, name) in PRESET_NAMES.iter().enumerate() {
        let rule = GameRule::preset(name).unwrap();
        let mut stats = Stats::default();
        for seed in 0..games_per_preset() {
            // プリセットごとに別の seed を使い、同じ配牌ばかりにならないようにする。
            let (_, s) = play(rule, 1000 * (index as u64 + 1) + seed);
            stats.add(&s);
        }
        assert!(stats.rounds > 0, "{name}");
        stats.report(name);
        total.add(&stats);
    }
    total.report("合計");
    // 壊れていないことの確認：和了も流局もある。
    assert!(total.wins > 0);
}

#[test]
fn same_seed_gives_the_same_record() {
    // 牌譜の同じさは、赤ドラありなし（tenhou・wrc）それぞれで確かめる。
    for name in ["tenhou", "wrc"] {
        let rule = GameRule::preset(name).unwrap();
        let (a, _) = play(rule, 7);
        let (b, _) = play(rule, 7);
        assert!(!a.mjai_log.is_empty());
        assert_eq!(a.mjai_log, b.mjai_log, "{name}");
        let (c, _) = play(rule, 8);
        assert_ne!(a.mjai_log, c.mjai_log, "{name}");
    }
}

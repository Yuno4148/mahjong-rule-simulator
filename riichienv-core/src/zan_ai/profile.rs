//! 入力の計算の、部分ごとの時間の計測（`colab/measure_zan.py` が使う）。
//!
//! 計測を始めたスレッドの中でだけ、時間を足す。ふだん（計測していないとき）は、時間を読まずに、そのまま実行する。

use std::cell::{Cell, RefCell};
use std::time::Instant;

/// 部分の名前（この並びの番号で、時間を足す）。
pub const PARTS: [&str; 15] = [
    "danger_now",
    "round_players",
    "discards_melds",
    "kinds",
    "hand",
    "candidates",
    "cand_tokens",
    "hv_total",
    "hv_shanten",
    "hv_ukeire",
    "hv_waits",
    "hv_shape",
    "hv_good_rate",
    "hv_wait_values",
    "hv_ura_tobi_ippatsu",
];

pub const DANGER_NOW: usize = 0;
pub const ROUND_PLAYERS: usize = 1;
pub const DISCARDS_MELDS: usize = 2;
pub const KIND_TOKENS: usize = 3;
pub const HAND: usize = 4;
pub const CANDIDATES: usize = 5;
pub const CAND_TOKENS: usize = 6;
pub const HV_TOTAL: usize = 7;
pub const HV_SHANTEN: usize = 8;
pub const HV_UKEIRE: usize = 9;
pub const HV_WAITS: usize = 10;
pub const HV_SHAPE: usize = 11;
pub const HV_GOOD_RATE: usize = 12;
pub const HV_WAIT_VALUES: usize = 13;
pub const HV_URA_TOBI_IPPATSU: usize = 14;

/// 確かめで数えるもの（この並びの番号で、数を足す）。
/// 好形テンパイ率：速くした計算を確かめ用の計算と比べた数、食い違った数。
/// 手の値：求めた数、そのうち同じ手の結果を使い回した数、使い回した値が計算し直した値と食い違った数。
pub const COUNTS: [&str; 5] = [
    "good_rate_checked",
    "good_rate_mismatch",
    "hand_values",
    "hand_values_reused",
    "hand_values_reuse_mismatch",
];

pub const GOOD_RATE_CHECKED: usize = 0;
pub const GOOD_RATE_MISMATCH: usize = 1;
pub const HAND_VALUES: usize = 2;
pub const HAND_VALUES_REUSED: usize = 3;
pub const HAND_VALUES_REUSE_MISMATCH: usize = 4;

thread_local! {
    static TIMES: RefCell<Option<[f64; PARTS.len()]>> = const { RefCell::new(None) };
    /// 確かめ（速くした計算が、確かめ用の計算と同じか）で数えた数（`COUNTS` の並び）。確かめないときは None。
    static CHECK: Cell<Option<[u32; COUNTS.len()]>> = const { Cell::new(None) };
}

/// 確かめをしているか。
pub fn checking() -> bool {
    CHECK.with(|c| c.get().is_some())
}

/// 確かめの数（`COUNTS` の番号 `which`）を、1つ足す。確かめをしていないときは、何もしない。
pub fn count(which: usize) {
    CHECK.with(|c| {
        if let Some(mut counts) = c.get() {
            counts[which] += 1;
            c.set(Some(counts));
        }
    });
}

/// `f` を実行する。計測中なら、かかった時間を `part` に足す。
pub fn timed<T>(part: usize, f: impl FnOnce() -> T) -> T {
    if !TIMES.with(|t| t.borrow().is_some()) {
        return f();
    }
    let start = Instant::now();
    let out = f();
    let spent = start.elapsed().as_secs_f64();
    TIMES.with(|t| {
        if let Some(times) = t.borrow_mut().as_mut() {
            times[part] += spent;
        }
    });
    out
}

/// `f` を、計測しながら実行する。結果と、部分ごとの時間（秒。`PARTS` の並び）と、確かめで数えた数（`COUNTS` の並び）を
/// 返す。`check` が真なら、速くした計算を確かめ用の計算と比べる（その分、時間は長く出る）。
pub fn run<T>(check: bool, f: impl FnOnce() -> T) -> (T, [f64; PARTS.len()], [u32; COUNTS.len()]) {
    TIMES.with(|t| *t.borrow_mut() = Some([0.0; PARTS.len()]));
    CHECK.with(|c| c.set(if check { Some([0; COUNTS.len()]) } else { None }));
    let out = f();
    let times = TIMES.with(|t| t.borrow_mut().take());
    let counts = CHECK.with(|c| c.replace(None));
    (
        out,
        times.unwrap_or([0.0; PARTS.len()]),
        counts.unwrap_or([0; COUNTS.len()]),
    )
}

//! 観測から、見えている枚数と見えていない枚数を出す（docs/sanma_zan_ai_design.md 3.0）。

use crate::observation_3p::Observation3P;
use crate::state_3p::wall::{FLOWER_KIND, SHIRO_POCCHI};
use crate::types::TILE_MAX;

/// 牌の種類の数（34種類と華牌）。
pub const KINDS: usize = TILE_MAX + 1;

/// 萬子の2〜8か。
pub fn is_absent_kind(k: usize) -> bool {
    (1..=7).contains(&k)
}

/// 自分から見えている枚数（35種類）：自分の手牌、全員の捨て牌（鳴かれた牌は副露の側で数える）、全員の副露、
/// ドラ表示牌、オープンリーチで見せている手牌、抜いた華牌。
pub fn seen_counts(obs: &Observation3P) -> [u8; KINDS] {
    let mut seen = [0u8; KINDS];
    let mut add = |t: u32| {
        let k = (t / 4) as usize;
        if k < KINDS {
            seen[k] += 1;
        }
    };
    let me = obs.player_id as usize;
    for &t in &obs.hands[me] {
        add(t);
    }
    for row in &obs.river_zan {
        if row[5] == 0 {
            add(row[1] as u32);
        }
    }
    for ms in &obs.melds {
        for m in ms {
            for &t in &m.tiles {
                add(t as u32);
            }
        }
    }
    for &t in &obs.dora_indicators {
        add(t);
    }
    for (i, h) in obs.open_hands.iter().enumerate() {
        if i != me {
            for &t in h {
                add(t);
            }
        }
    }
    for f in &obs.flowers {
        for &t in f {
            add(t);
        }
    }
    seen
}

/// 見えていない枚数 n（35種類）。萬子の2〜8は0。
pub fn unseen_counts(seen: &[u8; KINDS]) -> [u8; KINDS] {
    std::array::from_fn(|k| {
        if is_absent_kind(k) {
            0
        } else {
            4u8.saturating_sub(seen[k])
        }
    })
}

/// 見えていない牌の総数 N。
pub fn unseen_total(n: &[u8; KINDS]) -> u32 {
    n.iter().map(|&v| v as u32).sum()
}

/// 白ポッチ（牌の番号127）が、自分から見えているか。
pub fn pocchi_seen(obs: &Observation3P) -> bool {
    let me = obs.player_id as usize;
    let p = SHIRO_POCCHI as u32;
    obs.hands[me].contains(&p)
        || obs.river_zan.iter().any(|r| r[1] as u32 == p)
        || obs
            .melds
            .iter()
            .flatten()
            .any(|m| m.tiles.contains(&SHIRO_POCCHI))
        || obs.dora_indicators.contains(&p)
        || obs.open_hands.iter().flatten().any(|&t| t == p)
}

/// 席 `seat` の自風の牌の種類（東27・南28・西29）。
pub fn seat_wind_kind(obs: &Observation3P, seat: usize) -> u8 {
    27 + ((seat + 3 - obs.oya as usize) % 3) as u8
}

/// 華牌の種類。
pub const FLOWER: usize = FLOWER_KIND as usize;

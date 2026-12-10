//! 祝儀の値（docs/sanma_zan_ai_design.md 3.9）。種類ごとに分けて、規則で計算する。

use crate::observation_3p::Observation3P;
use crate::state_3p::wall::{FLOWER_TILES, SHIRO_POCCHI};
use crate::types::Meld;
use crate::zan_ai::points::WaitValue;
use crate::zan_ai::view::{FLOWER, KINDS, is_absent_kind, pocchi_seen};
use crate::zan_eval::next_dora_kind;

/// 牌の種類 k をドラにする表示牌の種類（萬子の1と9の入れ替わり、華牌は華牌）。
pub fn indicator_kinds_for(k: usize) -> Vec<usize> {
    (0..KINDS)
        .filter(|&p| !is_absent_kind(p))
        .filter(|&p| {
            let id = if p == FLOWER {
                FLOWER_TILES.start
            } else {
                (p * 4) as u8
            };
            next_dora_kind(id) as usize == k
        })
        .collect()
}

/// 一発でツモアガリになる確率（次の1回のツモ）。待ちの牌の n の和に、白ポッチがまだ見えていなくて、白が待ちでなければ
/// 1を加え、N で割る。華牌を引いて補充の牌でアガる道は数えない。
pub fn ippatsu_tsumo_prob(obs: &Observation3P, waits: &[u8], n: &[u8; KINDS], total: u32) -> f32 {
    if total == 0 {
        return 0.0;
    }
    let mut hits: u32 = waits.iter().map(|&w| n[w as usize] as u32).sum();
    if !pocchi_seen(obs) && !waits.contains(&(SHIRO_POCCHI / 4)) {
        hits += 1;
    }
    hits as f32 / total as f32
}

/// 待ちの牌 `win_kind` でアガったときに乗る裏ドラの枚数の見込み。表示牌の数（いまのドラ表示牌の数）だけ、アガリの形の
/// 牌の種類（手牌・副露・アガリ牌・抜いた華牌）について「その種類をドラにする表示牌の種類の n ÷ N × その種類の枚数」を足す。
pub fn ura_expectation(
    obs: &Observation3P,
    hand: &[u8],
    melds: &[Meld],
    win_kind: u8,
    n: &[u8; KINDS],
    total: u32,
) -> f32 {
    if total == 0 {
        return 0.0;
    }
    let me = obs.player_id as usize;
    let mut count = [0u32; KINDS];
    for &t in hand {
        count[(t / 4) as usize] += 1;
    }
    for m in melds {
        for &t in &m.tiles {
            count[(t / 4) as usize] += 1;
        }
    }
    count[win_kind as usize] += 1;
    count[FLOWER] += obs.flowers[me].len() as u32;
    let mut per_indicator = 0.0f32;
    for (k, &c) in count.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let p: u32 = indicator_kinds_for(k).iter().map(|&i| n[i] as u32).sum();
        per_indicator += p as f32 / total as f32 * c as f32;
    }
    per_indicator * obs.dora_indicators.len() as f32
}

/// 相手 `q` が、待ちの牌のアガリで0点以下になるか（ツモの場合、その相手からのロンの場合）。
pub fn tobi(obs: &Observation3P, v: &WaitValue, q: usize) -> (bool, bool) {
    let score = obs.scores[q];
    let tsumo = v.tsumo.win && score - v.tsumo.from[q] <= 0;
    let ron = v.ron.win && score - v.ron.from[q] <= 0;
    (tsumo, ron)
}

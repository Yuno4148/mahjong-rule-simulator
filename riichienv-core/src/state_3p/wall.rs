use rand::prelude::*;
use rand::rngs::StdRng;
use sha2::{Digest, Sha256};

use crate::rule_3p::WallKind;
use crate::types::{TILES_4P, is_sanma_excluded_tile};

/// 華牌の牌の番号（4枚。種類は 34）。ザンルールの山（[`WallKind::Zan`]）だけにある。
pub const FLOWER_TILES: std::ops::Range<u8> = 136..140;
/// 華牌の種類。
pub const FLOWER_KIND: u8 = 34;
/// 白ポッチの牌の番号（白の4枚のうちの1枚）。
pub const SHIRO_POCCHI: u8 = 127;

/// 華牌か。
pub fn is_flower(tile: u8) -> bool {
    FLOWER_TILES.contains(&tile)
}

/// # 3P dead wall layout (9 stacks = 18 tiles)
///
/// In 3P mahjong the dead wall has 9 stacks (18 tiles):
/// 4 stacks for rinshan + 5 stacks for dora indicators.
///
/// ```text
///             Dead wall (9 stacks = 18 tiles)                 Live wall
///   |<─────────────────────────────────────────────────>|<────────── ... ──>
///
///   Stack:  R1   R2   R3   R4    D1   D2   D3   D4   D5
///   Upper: [r0] [r2] [r4] [r6]  [d1] [d3] [d5] [d7] [d9]   ...
///   Lower: [r1] [r3] [r5] [r7]  [u1] [u3] [u5] [u7] [u9]   ...
///          ├── rinshan (8) ────┤├──── dora indicators (10) ────┤
/// ```
///
/// - **R1-R4** (4 stacks = 8 tiles): rinshan draw area for kan and kita.
///   Kita draws a rinshan tile but does NOT reveal a new dora indicator —
///   only kan triggers dora revelation.
/// - **D1-D5** (5 stacks = 10 tiles): dora indicator stacks.
///   Each stack holds one omote (dora indicator) and one ura (ura-dora).
///
/// For comparison, 4P has 7 stacks (14 tiles): 2 rinshan + 5 dora.
/// 3P doubles the rinshan area because kita also draws from it.
///
/// # Vec layout after reversal
///
/// ```text
///   tiles[0..8]    = rinshan R1-R4 (draw_rinshan_tile draws from here)
///   tiles[8..18]   = dora stacks D1-D5 (pre-extracted)
///   tiles[18..108] = live wall (pop draws from here)
/// ```
///
/// `drawable_count` is initialized to `tiles.len() - 14` after dealing.
///
/// # ザンルールの山（`WallKind::Zan`。docs/sanma_zan_design.md 4章、ルール表4章・13章）
///
/// 112枚（108枚と華牌4枚）。王牌は10枚：補充の牌8枚（4幢）と、表示牌の幢1つ（上段＝ドラ表示牌、下段＝裏ドラ
/// 表示牌）。並べ方は、いまの作りと同じ場所を使う。
///
/// ```text
///   tiles[0..8]    = 補充の牌。華牌を抜いたときとカンをしたときに、tiles[0] から順に引く
///                    （山の一番後ろの幢の上段、下段、1つ手前の幢の上段、…の順）。引いても補充しない
///   tiles[8..10]   = 最初の表示牌の幢（上段＝ドラ表示牌、下段＝裏ドラ表示牌）
///   tiles[10..]    = ツモれる山（pop で引く）。王牌の側の端 tiles[10+2k..12+2k] が、k+1 回目のカンの
///                    表示牌の幢（上段＝槓ドラ表示牌、下段＝槓裏表示牌）になり、ツモの対象から外れる
/// ```
///
/// 配牌（40枚）の後、ツモれる山は62枚（`drawable_count = tiles.len() - 10`）。補充の牌を引いても
/// `drawable_count` は減らない（[`WallState3P::draw_replacement`]）。カンの表示牌の幢をめくると2枚減る
/// （[`WallState3P::take_kan_indicator_stack`]）。表示牌の番号は、混ぜた時に、いまの作りと同じ場所
/// （`tiles[8+2i]`、`tiles[9+2i]`）から取り出しておく。
///
/// Wall state for 3-player mahjong (108 tiles, sanma hardcoded).
#[derive(Debug, Clone)]
pub struct WallState3P {
    pub tiles: Vec<u8>,
    pub dora_indicators: Vec<u8>,
    /// Pre-extracted dora indicator tiles (omote) in order D1..D5.
    pub dora_indicator_tiles: [u8; 5],
    /// Pre-extracted ura dora indicator tiles in order U1..U5.
    pub ura_indicator_tiles: [u8; 5],
    pub rinshan_draw_count: u8,
    pub pending_kan_dora_count: u8,
    pub drawable_count: u8,
    pub wall_digest: String,
    pub salt: String,
    pub seed: Option<u64>,
    pub hand_index: u64,
    /// 山の作り（三人打ちの設定の項目）。
    pub kind: WallKind,
}

impl WallState3P {
    pub fn new(seed: Option<u64>) -> Self {
        Self {
            tiles: Vec::new(),
            dora_indicators: Vec::new(),
            dora_indicator_tiles: [0; 5],
            ura_indicator_tiles: [0; 5],
            rinshan_draw_count: 0,
            pending_kan_dora_count: 0,
            drawable_count: 0,
            wall_digest: String::new(),
            salt: String::new(),
            seed,
            hand_index: 0,
            kind: WallKind::Current,
        }
    }

    /// 山の作り `kind` で作る。
    pub fn with_kind(seed: Option<u64>, kind: WallKind) -> Self {
        Self {
            kind,
            ..Self::new(seed)
        }
    }

    /// この山の作りの牌の集まり（牌の番号の小さい順）。
    pub fn tile_set(kind: WallKind) -> Vec<u8> {
        let mut w: Vec<u8> = (0..TILES_4P as u8)
            .filter(|&t| !is_sanma_excluded_tile(t))
            .collect();
        if kind == WallKind::Zan {
            w.extend(FLOWER_TILES);
        }
        w
    }

    /// 配牌の後に、ツモの対象にしない枚数（王牌）。
    pub fn dead_wall_size(&self) -> u8 {
        match self.kind {
            WallKind::Current => 14,
            WallKind::Zan => 10,
        }
    }

    /// ザンルールの山：補充の牌を1枚引く（華牌を抜いたとき、カンをしたとき）。ツモれる山は減らない。
    /// 補充の牌（8枚）が残っていなければ None。
    pub fn draw_replacement(&mut self) -> Option<u8> {
        debug_assert_eq!(self.kind, WallKind::Zan);
        if self.rinshan_draw_count >= 8 || self.tiles.is_empty() {
            return None;
        }
        self.rinshan_draw_count += 1;
        Some(self.tiles.remove(0))
    }

    /// ザンルールの山：カンの表示牌の幢をめくる。ツモれる山が2枚減る。表示牌（上段）を返す。
    /// ツモれる山が2枚に足りないか、表示牌がもう5つあれば None（その場合はカンできない。ルール表14章）。
    pub fn take_kan_indicator_stack(&mut self) -> Option<u8> {
        debug_assert_eq!(self.kind, WallKind::Zan);
        let count = self.dora_indicators.len();
        if self.drawable_count < 2 || count >= 5 {
            return None;
        }
        self.drawable_count -= 2;
        let tile = self.dora_indicator_tiles[count];
        self.dora_indicators.push(tile);
        Some(tile)
    }

    pub fn shuffle(&mut self) {
        // 3P: 108 tiles (no 2m-8m); the zan wall adds the 4 flowers.
        let mut w: Vec<u8> = Self::tile_set(self.kind);

        let mut rng = if let Some(episode_seed) = self.seed {
            let hand_seed = splitmix64(episode_seed.wrapping_add(self.hand_index));
            self.hand_index = self.hand_index.wrapping_add(1);
            StdRng::seed_from_u64(hand_seed)
        } else {
            self.hand_index = self.hand_index.wrapping_add(1);
            StdRng::from_rng(&mut rand::rng())
        };

        w.shuffle(&mut rng);
        self.salt = format!("{:016x}", rng.next_u64());

        // Calculate digest
        let mut hasher = Sha256::new();
        hasher.update(self.salt.as_bytes());
        for &t in &w {
            hasher.update([t]);
        }
        self.wall_digest = format!("{:x}", hasher.finalize());

        w.reverse();
        self.tiles = w;

        // Pre-extract dora/ura indicators from the dead wall layout.
        // After reversal: D_i omote at tiles[8+2i], ura at tiles[9+2i].
        for i in 0..5 {
            self.dora_indicator_tiles[i] = self.tiles[8 + 2 * i];
            self.ura_indicator_tiles[i] = self.tiles[9 + 2 * i];
        }

        self.dora_indicators.clear();
        self.dora_indicators.push(self.dora_indicator_tiles[0]);
        self.rinshan_draw_count = 0;
        self.pending_kan_dora_count = 0;
        self.drawable_count = 0;
    }

    /// Draw a tile for rinshan (dead wall draw after kan or kita).
    ///
    /// Takes from the dedicated rinshan area (8 tiles) at the front of the
    /// wall via `remove(0)`.  The maximum number of rinshan draws is 8
    /// (4 kan + 4 kita), which exactly matches the 8 dedicated slots.
    pub fn draw_rinshan_tile(&mut self) -> Option<u8> {
        if self.tiles.is_empty() {
            return None;
        }
        let tile = self.tiles.remove(0);
        self.drawable_count = self.drawable_count.saturating_sub(1);
        Some(tile)
    }

    /// 牌を並べて渡す（試験・牌譜の再生）。
    ///
    /// ザンルールの山（112枚）：渡した並びの先頭から配り、ツモる。末尾の10枚が王牌で、末尾から順に、補充の牌
    /// 8枚（引く順）、最初のドラ表示牌、その裏ドラ表示牌。カンの表示牌の幢は、その手前から2枚ずつ（表示牌、
    /// 裏の順）。
    pub fn load_wall(&mut self, tiles: Vec<u8>) {
        let mut t = tiles;
        if self.kind == WallKind::Zan {
            assert_eq!(t.len(), 112, "ザンルールの山は112枚");
            t.reverse();
            self.tiles = t;
            for i in 0..5 {
                self.dora_indicator_tiles[i] = self.tiles[8 + 2 * i];
                self.ura_indicator_tiles[i] = self.tiles[9 + 2 * i];
            }
            self.dora_indicators.clear();
            self.dora_indicators.push(self.dora_indicator_tiles[0]);
            self.rinshan_draw_count = 0;
            self.pending_kan_dora_count = 0;
            self.drawable_count = 0;
            return;
        }

        // MjSoul 3P dead wall layout (positions 94-107):
        //   Positions 94-99: dora stacks 1-3 (each pair [X,X+1] = ura,omote)
        //     Stack1=[98,99]  Stack2=[96,97]  Stack3=[94,95]
        //   Positions 100-107: rinshan draw area (8 tiles for up to 8 draws: kans+kitas)
        // Dora stacks 4-5 extend into the live wall area (positions 90-93):
        //     Stack4=[92,93]  Stack5=[90,91]
        // These are pre-extracted before any draws, so it's safe even if
        // those live wall positions are later drawn during normal play.
        if t.len() == 108 {
            // D1..D5 omote indicators
            self.dora_indicator_tiles = [t[99], t[97], t[95], t[93], t[91]];
            // U1..U5 ura indicators
            self.ura_indicator_tiles = [t[98], t[96], t[94], t[92], t[90]];
        }

        t.reverse();
        self.tiles = t;
        self.dora_indicators.clear();
        self.dora_indicators.push(self.dora_indicator_tiles[0]);
        self.rinshan_draw_count = 0;
        self.pending_kan_dora_count = 0;
        self.drawable_count = 0;
    }
}

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dealt_zan(seed: u64) -> WallState3P {
        let mut wall = WallState3P::with_kind(Some(seed), WallKind::Zan);
        wall.shuffle();
        for _ in 0..40 {
            wall.tiles.pop();
        }
        wall.drawable_count = wall.tiles.len() as u8 - wall.dead_wall_size();
        wall
    }

    #[test]
    fn zan_wall_has_112_tiles_with_four_flowers_and_62_drawable() {
        for seed in 0..200 {
            let mut wall = WallState3P::with_kind(Some(seed), WallKind::Zan);
            wall.shuffle();
            assert_eq!(wall.tiles.len(), 112);
            let mut sorted = wall.tiles.clone();
            sorted.sort();
            assert_eq!(sorted, WallState3P::tile_set(WallKind::Zan));
            assert_eq!(wall.tiles.iter().filter(|&&t| is_flower(t)).count(), 4);
            assert!(
                wall.tiles.iter().all(|&t| !(4..32).contains(&t)),
                "萬子の2〜8はない"
            );
            let wall = dealt_zan(seed);
            assert_eq!(wall.drawable_count, 62);
        }
    }

    #[test]
    fn zan_replacement_tiles_come_from_the_dead_wall_in_order_and_keep_the_live_wall() {
        let mut wall = dealt_zan(7);
        let expected: Vec<u8> = wall.tiles[0..8].to_vec();
        let indicator = (wall.tiles[8], wall.tiles[9]);
        let mut got = Vec::new();
        while let Some(t) = wall.draw_replacement() {
            got.push(t);
        }
        assert_eq!(got, expected);
        assert_eq!(
            wall.drawable_count, 62,
            "補充の牌を引いても、ツモれる山は減らない"
        );
        assert_eq!(
            (wall.dora_indicators[0], wall.ura_indicator_tiles[0]),
            indicator
        );
    }

    #[test]
    fn zan_kan_indicator_stack_is_taken_from_the_live_wall_end_two_tiles_each() {
        let mut wall = dealt_zan(11);
        // カンの表示牌の幢は、ツモれる山の王牌の側の端（tiles[10..]）から2枚ずつ。
        let stacks: Vec<(u8, u8)> = (0..4)
            .map(|k| (wall.tiles[10 + 2 * k], wall.tiles[11 + 2 * k]))
            .collect();
        for (k, &(omote, ura)) in stacks.iter().enumerate() {
            assert_eq!(wall.take_kan_indicator_stack(), Some(omote));
            assert_eq!(wall.ura_indicator_tiles[k + 1], ura);
            assert_eq!(wall.drawable_count, 62 - 2 * (k as u8 + 1));
        }
        assert_eq!(wall.dora_indicators.len(), 5);
        assert_eq!(wall.take_kan_indicator_stack(), None, "表示牌は5つまで");
        // ツモれる山を最後まで引いても、表示牌の幢の牌は出てこない。
        let reserved: Vec<u8> = stacks.iter().flat_map(|&(a, b)| [a, b]).collect();
        while wall.drawable_count > 0 {
            let t = wall.tiles.pop().unwrap();
            wall.drawable_count -= 1;
            assert!(!reserved.contains(&t));
        }
    }

    #[test]
    fn zan_kan_needs_two_drawable_tiles() {
        let mut wall = dealt_zan(3);
        wall.drawable_count = 2;
        assert!(wall.take_kan_indicator_stack().is_some());
        assert_eq!(wall.drawable_count, 0);
        let mut wall = dealt_zan(3);
        wall.drawable_count = 1;
        assert_eq!(wall.take_kan_indicator_stack(), None);
        assert_eq!(wall.drawable_count, 1);
    }

    #[test]
    fn zan_injected_wall_follows_the_documented_order() {
        let tiles = WallState3P::tile_set(WallKind::Zan);
        let mut wall = WallState3P::with_kind(None, WallKind::Zan);
        wall.load_wall(tiles.clone());
        // 先頭から配る。
        assert_eq!(wall.tiles.last(), Some(&tiles[0]));
        // 末尾から、補充の牌8枚、ドラ表示牌、裏ドラ表示牌。
        assert_eq!(wall.draw_replacement(), Some(tiles[111]));
        assert_eq!(wall.dora_indicators[0], tiles[103]);
        assert_eq!(wall.ura_indicator_tiles[0], tiles[102]);
        assert_eq!(
            (wall.dora_indicator_tiles[1], wall.ura_indicator_tiles[1]),
            (tiles[101], tiles[100])
        );
    }

    #[test]
    fn same_seed_gives_the_same_zan_wall() {
        let mut a = WallState3P::with_kind(Some(99), WallKind::Zan);
        let mut b = WallState3P::with_kind(Some(99), WallKind::Zan);
        a.shuffle();
        b.shuffle();
        assert_eq!(a.tiles, b.tiles);
    }

    /// Regression test for issue #183: `draw_rinshan_tile` must never
    /// consume dora/ura indicator tiles.
    #[test]
    fn test_rinshan_draw_does_not_consume_dora_indicators() {
        for seed in 0..1000 {
            let mut wall = WallState3P::new(Some(seed));
            wall.shuffle();

            // Save the dora/ura indicator tile IDs (these must never be drawn).
            let dora_tiles: Vec<u8> = wall.dora_indicator_tiles.to_vec();
            let ura_tiles: Vec<u8> = wall.ura_indicator_tiles.to_vec();
            let indicator_set: std::collections::HashSet<u8> =
                dora_tiles.iter().chain(ura_tiles.iter()).copied().collect();

            // Simulate dealing: pop ~40 tiles from the back (live wall).
            for _ in 0..40 {
                wall.tiles.pop();
            }
            wall.drawable_count = (wall.tiles.len() as u8).saturating_sub(14);

            // Simulate up to 8 rinshan draws (4 kans + 4 kitas max).
            for draw_num in 0..8 {
                if wall.drawable_count == 0 {
                    break;
                }
                let t = wall
                    .draw_rinshan_tile()
                    .expect("draw_rinshan_tile should succeed");
                wall.rinshan_draw_count += 1;

                assert!(
                    !indicator_set.contains(&t),
                    "seed={seed}, draw #{draw_num}: rinshan drew tile {t} \
                     which is a dora/ura indicator! dora={dora_tiles:?}, ura={ura_tiles:?}"
                );
            }
        }
    }

    /// Verify the shuffle layout: 8 rinshan slots at [0..8], dora
    /// indicator values pre-extracted from [8..18].
    #[test]
    fn test_dead_wall_layout_has_8_rinshan_slots() {
        let mut wall = WallState3P::new(Some(42));
        wall.shuffle();

        assert_eq!(wall.tiles.len(), 108);
        for i in 0..5 {
            assert_eq!(wall.dora_indicator_tiles[i], wall.tiles[8 + 2 * i]);
            assert_eq!(wall.ura_indicator_tiles[i], wall.tiles[9 + 2 * i]);
        }
    }

    /// Verify that the old behavior (always remove(0) with only 4 rinshan
    /// slots) WOULD have consumed dora indicators on the 5th+ draw.
    #[test]
    fn test_old_layout_remove0_would_consume_dora_indicators() {
        // Simulate the OLD layout: dora at tiles[4..14], only 4 rinshan slots.
        let mut found_collision = false;
        for seed in 0..100 {
            let mut wall = WallState3P::new(Some(seed));
            wall.shuffle();

            // Reconstruct old-style indicator positions (tiles[4..14])
            let mut old_indicators = std::collections::HashSet::new();
            for i in 0..5 {
                old_indicators.insert(wall.tiles[4 + 2 * i]);
                old_indicators.insert(wall.tiles[5 + 2 * i]);
            }

            // Simulate dealing
            for _ in 0..40 {
                wall.tiles.pop();
            }

            // Old behavior: always remove(0) with 4 rinshan slots
            for draw_num in 0..8 {
                if wall.tiles.is_empty() {
                    break;
                }
                let t = wall.tiles.remove(0);
                if draw_num >= 4 && old_indicators.contains(&t) {
                    found_collision = true;
                    break;
                }
            }
            if found_collision {
                break;
            }
        }
        assert!(
            found_collision,
            "Expected the old remove(0) approach with 4 rinshan slots to \
             consume dora indicators on the 5th+ draw"
        );
    }
}

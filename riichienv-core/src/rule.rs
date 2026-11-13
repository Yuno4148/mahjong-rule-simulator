#[cfg(feature = "python")]
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};

/// When kan dora indicators are revealed (item 6).
#[cfg_attr(
    feature = "python",
    pyclass(module = "riichienv._riichienv", eq, eq_int, from_py_object)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KanDora {
    /// No kan dora and no kan ura dora.
    Disabled = 0,
    /// Revealed right after any kan, before the rinshan draw.
    Immediate = 1,
    /// Ankan reveals immediately; daiminkan/kakan reveal after the rinshan
    /// draw (before the next discard). Tenhou behaviour.
    Delayed = 2,
}

/// Whether riichi may be declared when the live wall has fewer than 4 tiles (item 7).
#[cfg_attr(
    feature = "python",
    pyclass(module = "riichienv._riichienv", eq, eq_int, from_py_object)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RiichiWithoutDraw {
    /// At least 4 drawable tiles are required. Tenhou behaviour.
    Forbidden = 0,
    /// Allowed unless the declaration tile would be the houtei tile.
    ExceptHoutei = 1,
    /// Allowed even with the houtei tile.
    Allowed = 2,
}

/// Value of renhou (item 4). Renhou always adds to the other yaku.
#[cfg_attr(
    feature = "python",
    pyclass(module = "riichienv._riichienv", eq, eq_int, from_py_object)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Renhou {
    /// Not a yaku. Tenhou behaviour.
    Disabled = 0,
    /// A 4-han yaku added to the other yaku and dora.
    Mangan = 1,
    /// An 8-han yaku added to the other yaku and dora.
    Baiman = 2,
    /// A yakuman, combined with other yakuman only.
    Yakuman = 3,
}

/// How several simultaneous ron claims are resolved (item 14).
#[cfg_attr(
    feature = "python",
    pyclass(module = "riichienv._riichienv", eq, eq_int, from_py_object)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MultipleRon {
    /// Only the claimant closest to the discarder in turn order wins.
    Atamahane = 0,
    /// Two winners are allowed; three ron claims end in an abortive draw. Tenhou behaviour.
    DoubleRon = 1,
    /// Every claimant wins. MJSoul behaviour.
    TripleRon = 2,
}

/// Rule configuration for a 4-player game.
///
/// The numbered comments refer to the 30 items of `docs/design.md`.
/// Fields missing from a JSON document take the Tenhou values; unknown
/// fields are rejected.
#[cfg_attr(
    feature = "python",
    pyclass(module = "riichienv._riichienv", get_all, set_all, eq, from_py_object)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GameRule {
    // 1. Starting score / return score.
    pub starting_score: i32,
    pub return_score: i32,

    // 2. Rank points (uma, including oka) in units of 1,000 points.
    /// Fixed rank points for 1st to 4th place, used when `floating_uma` is `None`.
    pub uma: [i32; 4],
    /// Rank points indexed by the number of players at or above the starting
    /// score (0 to 4), then by place.
    pub floating_uma: Option<[[i32; 4]; 5]>,

    // 3. Red fives (5m, 5p, 5s, one each).
    pub aka_dora: bool,

    // 4. Optional yaku.
    pub ippatsu: bool,
    pub nagashi_mangan: bool,
    pub renhou: Renhou,

    // 5. Ura dora.
    pub ura_dora: bool,

    // 6. Kan dora and kan ura dora.
    pub kan_dora: KanDora,

    // 7. Riichi without a remaining draw.
    pub riichi_without_draw: RiichiWithoutDraw,

    // 8. Ankan after riichi and the conditions it must satisfy.
    pub riichi_ankan: bool,
    pub riichi_ankan_drawn_tile_only: bool,
    pub riichi_ankan_keep_mentsu: bool,
    pub riichi_ankan_keep_waits: bool,
    pub riichi_ankan_keep_yaku: bool,

    // 9. A riichi player may pass on a win (and becomes furiten).
    pub riichi_skip_win: bool,

    // 10. Open tanyao.
    pub kuitan: bool,

    // 11. Atozuke. When false an open hand must have a yaku on every wait.
    pub atozuke: bool,

    // 12. Temporary (same-turn) furiten.
    pub doujun_furiten: bool,

    // 13. Kuikae (swap calling) is forbidden.
    pub kuikae_forbidden: bool,

    // 14. Multiple ron.
    pub multiple_ron: MultipleRon,

    // 15. Abortive draws.
    pub kyuushu_kyuuhai: bool,
    pub suufon_renda: bool,
    pub suukan_sanra: bool,
    pub suucha_riichi: bool,

    // 16. Round 4 han 30 fu and 3 han 60 fu up to mangan.
    pub kiriage_mangan: bool,

    // 17. Fu for a pair of the double wind (seat wind == round wind): 2 or 4.
    pub double_wind_pair_fu: u8,

    // 18. Rinshan kaihou receives the 2 tsumo fu.
    pub rinshan_tsumo_fu: bool,

    // 19. Kazoe yakuman (13+ han scores as yakuman; otherwise capped at sanbaiman).
    pub kazoe_yakuman: bool,

    // 20. Double yakuman.
    /// Maximum yakuman multiple for combined yakuman. 0 means no limit.
    pub yakuman_limit: u8,
    pub is_kokushi_musou_13machi_double: bool,
    pub is_suuankou_tanki_double: bool,
    pub is_junsei_chuurenpoutou_double: bool,
    pub is_daisuushii_double: bool,

    // 21. Pao (liability payment) per yakuman.
    pub pao_daisangen: bool,
    pub pao_daisuushii: bool,
    pub pao_suukantsu: bool,
    /// MJSoul payment: the liable player pays only the liable yakuman portion.
    /// Read by three-player games only: four-player games always pay this way.
    pub yakuman_pao_is_liability_only: bool,

    // 22. Ron on an ankan for kokushi musou.
    pub allows_ron_on_ankan_for_kokushi_musou: bool,

    // 23. Noten penalty pool and formal tenpai.
    pub noten_penalty: i32,
    /// When false a tenpai hand needs a yaku on at least one wait.
    pub formal_tenpai: bool,

    // 24. The dealer also keeps the seat after an abortive draw.
    pub renchan_on_abortive_draw: bool,

    // 25. Points per honba (ron total; split between payers on tsumo).
    pub honba_points: i32,

    // 26. Agari-yame / tenpai-yame in the last round.
    pub agari_yame: bool,

    // 27. The game ends when a score drops below zero.
    pub tobi: bool,

    // 28. Sudden-death extension round (west round in hanchan, south round in tonpuusen).
    pub nishi_iri: bool,

    // 29. Riichi sticks left at the end of the game go to the top player.
    pub leftover_deposit_to_top: bool,

    // 30. Tied players split the rank points (otherwise the earlier seat ranks higher).
    pub uma_tie_split: bool,

    /// Treat the dealer's uninterrupted initial 14 tiles as hand tiles when
    /// recording a discard. This does not change the first-draw win context.
    /// Read by three-player games only: four-player games always do this.
    pub dealer_first_discard_is_tedashi: bool,
}

impl Default for GameRule {
    fn default() -> Self {
        Self::default_tenhou()
    }
}

/// Names accepted by [`GameRule::preset`].
pub const PRESET_NAMES: [&str; 6] = ["renmei", "saikouisen", "kyoukai", "wrc", "tenhou", "mjsoul"];

impl GameRule {
    pub fn default_tenhou() -> Self {
        Self {
            starting_score: 25000,
            return_score: 30000,
            uma: [0, 0, 0, 0],
            floating_uma: None,
            aka_dora: true,
            ippatsu: true,
            nagashi_mangan: true,
            renhou: Renhou::Disabled,
            ura_dora: true,
            kan_dora: KanDora::Delayed,
            riichi_without_draw: RiichiWithoutDraw::Forbidden,
            riichi_ankan: true,
            riichi_ankan_drawn_tile_only: true,
            riichi_ankan_keep_mentsu: false,
            riichi_ankan_keep_waits: true,
            riichi_ankan_keep_yaku: false,
            riichi_skip_win: true,
            kuitan: true,
            atozuke: true,
            doujun_furiten: true,
            kuikae_forbidden: true,
            multiple_ron: MultipleRon::DoubleRon,
            kyuushu_kyuuhai: true,
            suufon_renda: true,
            suukan_sanra: true,
            suucha_riichi: true,
            kiriage_mangan: false,
            double_wind_pair_fu: 4,
            rinshan_tsumo_fu: true,
            kazoe_yakuman: true,
            yakuman_limit: 0,
            is_kokushi_musou_13machi_double: false,
            is_suuankou_tanki_double: false,
            is_junsei_chuurenpoutou_double: false,
            is_daisuushii_double: false,
            pao_daisangen: true,
            pao_daisuushii: true,
            pao_suukantsu: false,
            yakuman_pao_is_liability_only: false,
            allows_ron_on_ankan_for_kokushi_musou: false,
            noten_penalty: 3000,
            formal_tenpai: true,
            renchan_on_abortive_draw: true,
            honba_points: 300,
            agari_yame: true,
            tobi: true,
            nishi_iri: true,
            leftover_deposit_to_top: true,
            uma_tie_split: false,
            dealer_first_discard_is_tedashi: false,
        }
    }

    pub fn default_mjsoul() -> Self {
        Self {
            is_kokushi_musou_13machi_double: true,
            is_suuankou_tanki_double: true,
            is_junsei_chuurenpoutou_double: true,
            is_daisuushii_double: true,
            yakuman_pao_is_liability_only: true,
            allows_ron_on_ankan_for_kokushi_musou: true,
            multiple_ron: MultipleRon::TripleRon,
            dealer_first_discard_is_tedashi: true,
            ..Self::default_tenhou()
        }
    }

    /// Settings shared by the four professional rule sets.
    fn professional_base() -> Self {
        Self {
            starting_score: 30000,
            return_score: 30000,
            aka_dora: false,
            nagashi_mangan: false,
            renhou: Renhou::Disabled,
            kan_dora: KanDora::Immediate,
            riichi_without_draw: RiichiWithoutDraw::Allowed,
            multiple_ron: MultipleRon::Atamahane,
            kyuushu_kyuuhai: false,
            suufon_renda: false,
            suukan_sanra: false,
            suucha_riichi: false,
            kiriage_mangan: true,
            double_wind_pair_fu: 2,
            yakuman_limit: 4,
            pao_daisangen: false,
            pao_daisuushii: false,
            pao_suukantsu: false,
            renchan_on_abortive_draw: false,
            agari_yame: false,
            tobi: false,
            nishi_iri: false,
            leftover_deposit_to_top: false,
            uma_tie_split: true,
            ..Self::default_tenhou()
        }
    }

    /// Japan Professional Mahjong League (日本プロ麻雀連盟) official rules.
    pub fn default_renmei() -> Self {
        Self {
            uma: [0, 0, 0, 0],
            floating_uma: Some([
                [0, 0, 0, 0],
                [12, -1, -3, -8],
                [8, 4, -4, -8],
                [8, 3, 1, -12],
                [0, 0, 0, 0],
            ]),
            ippatsu: false,
            ura_dora: false,
            kan_dora: KanDora::Disabled,
            riichi_without_draw: RiichiWithoutDraw::ExceptHoutei,
            riichi_ankan_drawn_tile_only: false,
            riichi_ankan_keep_mentsu: true,
            riichi_ankan_keep_waits: false,
            riichi_ankan_keep_yaku: true,
            kiriage_mangan: false,
            kazoe_yakuman: true,
            pao_daisangen: true,
            pao_daisuushii: true,
            pao_suukantsu: true,
            ..Self::professional_base()
        }
    }

    /// Saikouisen (最高位戦日本プロ麻雀協会) rules.
    pub fn default_saikouisen() -> Self {
        Self {
            uma: [30, 10, -10, -30],
            riichi_ankan_drawn_tile_only: true,
            riichi_ankan_keep_mentsu: true,
            riichi_ankan_keep_waits: true,
            riichi_ankan_keep_yaku: false,
            kazoe_yakuman: false,
            ..Self::professional_base()
        }
    }

    /// Nihon Pro Mahjong Kyokai (日本プロ麻雀協会) official rules.
    pub fn default_kyoukai() -> Self {
        Self {
            starting_score: 25000,
            return_score: 30000,
            uma: [50, 10, -10, -30],
            riichi_ankan_drawn_tile_only: false,
            riichi_ankan_keep_mentsu: true,
            riichi_ankan_keep_waits: false,
            riichi_ankan_keep_yaku: false,
            kazoe_yakuman: false,
            ..Self::professional_base()
        }
    }

    /// World Riichi Championship rules.
    pub fn default_wrc() -> Self {
        Self {
            uma: [15, 5, -5, -15],
            renhou: Renhou::Mangan,
            riichi_ankan_drawn_tile_only: true,
            riichi_ankan_keep_mentsu: true,
            riichi_ankan_keep_waits: true,
            riichi_ankan_keep_yaku: false,
            kazoe_yakuman: true,
            yakuman_limit: 0,
            pao_daisangen: true,
            pao_daisuushii: true,
            pao_suukantsu: true,
            ..Self::professional_base()
        }
    }

    /// Look up a preset by name (see [`PRESET_NAMES`]).
    pub fn preset(name: &str) -> Option<Self> {
        match name {
            "renmei" => Some(Self::default_renmei()),
            "saikouisen" => Some(Self::default_saikouisen()),
            "kyoukai" => Some(Self::default_kyoukai()),
            "wrc" => Some(Self::default_wrc()),
            "tenhou" => Some(Self::default_tenhou()),
            "mjsoul" => Some(Self::default_mjsoul()),
            _ => None,
        }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("GameRule serializes to JSON")
    }

    /// Parse and validate a rule written by [`GameRule::to_json`] (or by hand).
    pub fn from_json(text: &str) -> Result<Self, String> {
        let rule: Self = serde_json::from_str(text).map_err(|e| e.to_string())?;
        rule.validate()?;
        Ok(rule)
    }

    /// Reject values the 4-player settlement cannot split evenly.
    pub fn validate(&self) -> Result<(), String> {
        // 1 to 3 tenpai players receive and 3 to 1 noten players pay.
        if self.noten_penalty < 0 || self.noten_penalty % 6 != 0 {
            return Err(format!(
                "noten_penalty must be a non-negative multiple of 6, got {}",
                self.noten_penalty
            ));
        }
        // Three payers share the honba on tsumo.
        if self.honba_points < 0 || self.honba_points % 3 != 0 {
            return Err(format!(
                "honba_points must be a non-negative multiple of 3, got {}",
                self.honba_points
            ));
        }
        Ok(())
    }

    /// Three ron claims end in an abortive draw (RiichiEnv's `sanchaho_is_draw`).
    pub fn sanchaho_is_draw(&self) -> bool {
        self.multiple_ron == MultipleRon::DoubleRon
    }

    /// Tiles the caller may not discard right after a chi or pon (kuikae):
    /// the called tile, and for a chi from a sequence end the tile on the other
    /// side. Compared by tile type. Empty when kuikae is allowed.
    pub fn kuikae_forbidden_discards(
        &self,
        call: crate::action::ActionType,
        called_tile: u8,
        consume_tiles: &[u8],
    ) -> Vec<u8> {
        use crate::action::ActionType;
        let mut forbidden = Vec::new();
        if !self.kuikae_forbidden {
            return forbidden;
        }
        match call {
            ActionType::Pon => forbidden.push(called_tile),
            ActionType::Chi => {
                forbidden.push(called_tile);
                let t34 = called_tile / 4;
                let mut consumed_34: Vec<u8> = consume_tiles.iter().map(|&x| x / 4).collect();
                consumed_34.sort();
                if consumed_34.len() == 2 {
                    if consumed_34[0] == t34 + 1 && consumed_34[1] == t34 + 2 {
                        if t34 % 9 <= 5 {
                            forbidden.push((t34 + 3) * 4);
                        }
                    } else if t34 >= 2
                        && consumed_34[1] == t34 - 1
                        && consumed_34[0] == t34 - 2
                        && t34 % 9 >= 3
                    {
                        forbidden.push((t34 - 3) * 4);
                    }
                }
            }
            _ => {}
        }
        forbidden
    }

    /// Whether the wall still allows a riichi declaration.
    pub fn riichi_allowed_with_drawable(&self, drawable_count: u8) -> bool {
        match self.riichi_without_draw {
            RiichiWithoutDraw::Forbidden => drawable_count >= 4,
            RiichiWithoutDraw::ExceptHoutei => drawable_count >= 1,
            RiichiWithoutDraw::Allowed => true,
        }
    }

    /// Yakuman multiple of a yakuman yaku id under this rule.
    pub fn yakuman_value(&self, yaku_id: u32) -> u32 {
        match yaku_id {
            47 if self.is_junsei_chuurenpoutou_double => 2,
            48 if self.is_suuankou_tanki_double => 2,
            49 if self.is_kokushi_musou_13machi_double => 2,
            50 if self.is_daisuushii_double => 2,
            _ => 1,
        }
    }

    /// Han used for the payment: a yakuman is `13 * multiple` (capped by the
    /// limit); a count of 13 han or more scores as one yakuman with kazoe
    /// yakuman, otherwise as sanbaiman.
    pub fn scoring_han(&self, han: u32, is_yakuman: bool) -> u32 {
        if is_yakuman {
            13 * self.cap_yakuman(han / 13)
        } else if han >= 13 {
            if self.kazoe_yakuman { 13 } else { 12 }
        } else {
            han
        }
    }

    /// Apply the combined-yakuman limit to a yakuman multiple.
    pub fn cap_yakuman(&self, multiple: u32) -> u32 {
        if self.yakuman_limit > 0 {
            multiple.min(self.yakuman_limit as u32)
        } else {
            multiple
        }
    }
}

#[cfg(feature = "python")]
fn py_value_to_json(value: &Bound<'_, PyAny>) -> PyResult<serde_json::Value> {
    let enum_value = if let Ok(v) = value.extract::<KanDora>() {
        Some(serde_json::to_value(v))
    } else if let Ok(v) = value.extract::<RiichiWithoutDraw>() {
        Some(serde_json::to_value(v))
    } else if let Ok(v) = value.extract::<MultipleRon>() {
        Some(serde_json::to_value(v))
    } else if let Ok(v) = value.extract::<Renhou>() {
        Some(serde_json::to_value(v))
    } else {
        None
    };
    if let Some(v) = enum_value {
        return v.map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()));
    }
    let json = value.py().import("json")?;
    let text: String = json.call_method1("dumps", (value,))?.extract()?;
    serde_json::from_str(&text).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}

#[cfg(feature = "python")]
fn rule_err(e: impl std::fmt::Display) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(format!("invalid GameRule: {}", e))
}

#[cfg(feature = "python")]
#[pymethods]
impl GameRule {
    /// Create a rule from the Tenhou values, overriding the given fields.
    /// Enum fields also accept their variant names as strings.
    #[new]
    #[pyo3(signature = (**kwargs))]
    pub fn py_new(kwargs: Option<&Bound<'_, pyo3::types::PyDict>>) -> PyResult<Self> {
        let mut doc = serde_json::to_value(Self::default_tenhou()).map_err(rule_err)?;
        if let Some(kwargs) = kwargs {
            let obj = doc
                .as_object_mut()
                .expect("GameRule serializes to an object");
            for (key, value) in kwargs.iter() {
                let key: String = key.extract()?;
                if !obj.contains_key(&key) {
                    return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                        "GameRule has no field '{}'",
                        key
                    )));
                }
                obj.insert(key, py_value_to_json(&value)?);
            }
        }
        let rule: Self = serde_json::from_value(doc).map_err(rule_err)?;
        rule.validate().map_err(rule_err)?;
        Ok(rule)
    }

    #[staticmethod]
    #[pyo3(name = "default_tenhou")]
    pub fn py_default_tenhou() -> Self {
        Self::default_tenhou()
    }

    #[staticmethod]
    #[pyo3(name = "default_mjsoul")]
    pub fn py_default_mjsoul() -> Self {
        Self::default_mjsoul()
    }

    #[staticmethod]
    #[pyo3(name = "default_renmei")]
    pub fn py_default_renmei() -> Self {
        Self::default_renmei()
    }

    #[staticmethod]
    #[pyo3(name = "default_saikouisen")]
    pub fn py_default_saikouisen() -> Self {
        Self::default_saikouisen()
    }

    #[staticmethod]
    #[pyo3(name = "default_kyoukai")]
    pub fn py_default_kyoukai() -> Self {
        Self::default_kyoukai()
    }

    #[staticmethod]
    #[pyo3(name = "default_wrc")]
    pub fn py_default_wrc() -> Self {
        Self::default_wrc()
    }

    #[staticmethod]
    #[pyo3(name = "preset")]
    pub fn py_preset(name: &str) -> PyResult<Self> {
        Self::preset(name).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "unknown rule preset '{}' (expected one of {:?})",
                name, PRESET_NAMES
            ))
        })
    }

    #[staticmethod]
    #[pyo3(name = "preset_names")]
    pub fn py_preset_names() -> Vec<&'static str> {
        PRESET_NAMES.to_vec()
    }

    #[pyo3(name = "to_json")]
    pub fn py_to_json(&self) -> String {
        self.to_json()
    }

    #[staticmethod]
    #[pyo3(name = "from_json")]
    pub fn py_from_json(text: &str) -> PyResult<Self> {
        Self::from_json(text).map_err(rule_err)
    }

    /// Save the rule as a JSON file.
    pub fn save(&self, path: std::path::PathBuf) -> PyResult<()> {
        std::fs::write(&path, self.to_json() + "\n")
            .map_err(|e| pyo3::exceptions::PyOSError::new_err(format!("{}: {}", path.display(), e)))
    }

    /// Load a rule from a JSON file written by `save` (or by hand).
    #[staticmethod]
    pub fn load(path: std::path::PathBuf) -> PyResult<Self> {
        let text = std::fs::read_to_string(&path).map_err(|e| {
            pyo3::exceptions::PyOSError::new_err(format!("{}: {}", path.display(), e))
        })?;
        Self::from_json(&text).map_err(rule_err)
    }

    fn __repr__(&self) -> String {
        let doc = serde_json::to_value(self).expect("GameRule serializes to JSON");
        let fields: Vec<String> = doc
            .as_object()
            .expect("GameRule serializes to an object")
            .iter()
            .map(|(k, v)| format!("{}={}", k, v))
            .collect();
        format!("GameRule({})", fields.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kuikae_forbidden_discards_by_call() {
        use crate::action::ActionType;
        let rule = GameRule::default_tenhou();
        let kinds = |tiles: Vec<u8>| tiles.into_iter().map(|t| t / 4).collect::<Vec<_>>();
        // ポン：鳴いた牌の種類だけ。
        assert_eq!(
            kinds(rule.kuikae_forbidden_discards(ActionType::Pon, 8, &[9, 10])),
            vec![2]
        );
        // 3mを45mでチー：3mと、反対側の6m。
        assert_eq!(
            kinds(rule.kuikae_forbidden_discards(ActionType::Chi, 8, &[12, 16])),
            vec![2, 5]
        );
        // 1mを23mでチー：1mと4m。
        assert_eq!(
            kinds(rule.kuikae_forbidden_discards(ActionType::Chi, 0, &[4, 8])),
            vec![0, 3]
        );
        // 9mを78mでチー：9mと6m。
        assert_eq!(
            kinds(rule.kuikae_forbidden_discards(ActionType::Chi, 32, &[24, 28])),
            vec![8, 5]
        );
        // 3mを12mでチー：反対側（0m）はないので3mだけ。
        assert_eq!(
            kinds(rule.kuikae_forbidden_discards(ActionType::Chi, 8, &[0, 4])),
            vec![2]
        );
        // 3mを24mでチー（嵌張）：3mだけ。
        assert_eq!(
            kinds(rule.kuikae_forbidden_discards(ActionType::Chi, 8, &[4, 12])),
            vec![2]
        );
        // 7mを89mでチー：反対側（10m）はないので7mだけ。
        assert_eq!(
            kinds(rule.kuikae_forbidden_discards(ActionType::Chi, 24, &[28, 32])),
            vec![6]
        );
        // 大明槓には喰い替えがない。
        assert!(
            rule.kuikae_forbidden_discards(ActionType::Daiminkan, 8, &[9, 10, 11])
                .is_empty()
        );
        // 喰い替えを認めるルールでは何も禁じない。
        let allowed = GameRule {
            kuikae_forbidden: false,
            ..GameRule::default_tenhou()
        };
        assert!(
            allowed
                .kuikae_forbidden_discards(ActionType::Chi, 8, &[12, 16])
                .is_empty()
        );
    }

    #[test]
    fn presets_round_trip_through_json() {
        for name in PRESET_NAMES {
            let rule = GameRule::preset(name).unwrap();
            let back = GameRule::from_json(&rule.to_json()).unwrap();
            assert_eq!(rule, back, "{name}");
        }
        assert!(GameRule::preset("unknown").is_none());
    }

    #[test]
    fn unknown_or_unsplittable_values_are_rejected() {
        // RiichiEnv's sanchaho_is_draw is now part of multiple_ron.
        assert!(GameRule::from_json(r#"{"sanchaho_is_draw": false}"#).is_err());
        assert!(GameRule::from_json(r#"{"kandora": "Disabled"}"#).is_err());
        assert!(GameRule::from_json(r#"{"noten_penalty": 1000}"#).is_err());
        assert!(GameRule::from_json(r#"{"honba_points": 1000}"#).is_err());
        assert!(GameRule::from_json(r#"{"noten_penalty": 1500, "honba_points": 600}"#).is_ok());
        for name in PRESET_NAMES {
            assert!(GameRule::preset(name).unwrap().validate().is_ok());
        }
    }

    #[test]
    fn missing_json_fields_take_tenhou_values() {
        let rule =
            GameRule::from_json(r#"{"aka_dora": false, "multiple_ron": "Atamahane"}"#).unwrap();
        assert!(!rule.aka_dora);
        assert_eq!(rule.multiple_ron, MultipleRon::Atamahane);
        assert_eq!(
            GameRule {
                aka_dora: true,
                multiple_ron: MultipleRon::DoubleRon,
                ..rule
            },
            GameRule::default_tenhou()
        );
    }

    #[test]
    fn mjsoul_differs_from_tenhou_only_in_riichienv_flags() {
        let tenhou = GameRule::default_tenhou();
        let mjsoul = GameRule::default_mjsoul();
        assert_eq!(
            GameRule {
                is_kokushi_musou_13machi_double: false,
                is_suuankou_tanki_double: false,
                is_junsei_chuurenpoutou_double: false,
                is_daisuushii_double: false,
                yakuman_pao_is_liability_only: false,
                allows_ron_on_ankan_for_kokushi_musou: false,
                multiple_ron: MultipleRon::DoubleRon,
                dealer_first_discard_is_tedashi: false,
                ..mjsoul
            },
            tenhou
        );
    }

    #[test]
    fn preset_values_follow_the_comparison_table() {
        let renmei = GameRule::default_renmei();
        let saikouisen = GameRule::default_saikouisen();
        let kyoukai = GameRule::default_kyoukai();
        let wrc = GameRule::default_wrc();

        assert_eq!((renmei.starting_score, renmei.return_score), (30000, 30000));
        assert_eq!(
            (kyoukai.starting_score, kyoukai.return_score),
            (25000, 30000)
        );
        assert_eq!(saikouisen.uma, [30, 10, -10, -30]);
        assert_eq!(kyoukai.uma, [50, 10, -10, -30]);
        assert_eq!(wrc.uma, [15, 5, -5, -15]);
        assert_eq!(renmei.floating_uma.unwrap()[1], [12, -1, -3, -8]);

        for rule in [renmei, saikouisen, kyoukai, wrc] {
            assert!(!rule.aka_dora);
            assert!(!rule.nagashi_mangan);
            assert_eq!(rule.multiple_ron, MultipleRon::Atamahane);
            assert!(
                !rule.kyuushu_kyuuhai
                    && !rule.suufon_renda
                    && !rule.suukan_sanra
                    && !rule.suucha_riichi
            );
            assert_eq!(rule.double_wind_pair_fu, 2);
            assert!(!rule.agari_yame && !rule.tobi && !rule.nishi_iri);
            assert!(!rule.leftover_deposit_to_top);
            assert!(!rule.renchan_on_abortive_draw);
            assert!(rule.uma_tie_split);
        }
        assert!(!renmei.ippatsu && !renmei.ura_dora);
        assert_eq!(renmei.kan_dora, KanDora::Disabled);
        assert!(!renmei.kiriage_mangan && saikouisen.kiriage_mangan);
        assert_eq!(wrc.renhou, Renhou::Mangan);
        assert_eq!(kyoukai.renhou, Renhou::Disabled);
        assert_eq!(wrc.yakuman_limit, 0);
        assert_eq!(renmei.yakuman_limit, 4);
        assert!(!saikouisen.kazoe_yakuman && !kyoukai.kazoe_yakuman && wrc.kazoe_yakuman);
        assert!(renmei.pao_suukantsu && wrc.pao_suukantsu && !saikouisen.pao_daisangen);
    }
}

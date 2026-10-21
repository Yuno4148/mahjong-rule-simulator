//! One or more tests per rule item (numbers follow docs/design.md).

use std::collections::HashMap;

use riichienv_core::action::{Action, ActionType, Phase};
use riichienv_core::hand_evaluator::HandEvaluator;
use riichienv_core::parser::parse_hand_internal;
use riichienv_core::rule::{GameRule, KanDora, MultipleRon, Renhou, RiichiWithoutDraw};
use riichienv_core::score::{ScoreOptions, calculate_score_with_options};
use riichienv_core::state::GameState;
use riichienv_core::state::legal_actions::GameStateLegalActions;
use riichienv_core::types::{Conditions, Meld, MeldType, Wind};
use riichienv_core::yaku;
use serde_json::Value;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Tile ids for an MPSZ string (0 = red five). Copies are assigned in order.
fn t(text: &str) -> Vec<u8> {
    parse_hand_internal(text).unwrap().0
}

/// Tile id of a tile type (0-33) and copy (0-3).
fn id(t34: u8, copy: u8) -> u8 {
    t34 * 4 + copy
}

fn pon(t34: u8, from: i8) -> Meld {
    Meld::new(
        MeldType::Pon,
        vec![id(t34, 0), id(t34, 1), id(t34, 2)],
        true,
        from,
        Some(id(t34, 2)),
    )
}

fn ankan(t34: u8) -> Meld {
    Meld::new(
        MeldType::Ankan,
        (0..4).map(|c| id(t34, c)).collect(),
        false,
        -1,
        None,
    )
}

/// Noten 13-tile filler hands, one per seat.
fn noten(pid: usize) -> Vec<u8> {
    t([
        "159m159p159s1234z",
        "2468m2468p2468s5z",
        "37m37p37s1234567z",
        "1357m1357p1357s7z",
    ][pid])
}

/// A single-round game in a neutral position: all hands noten, player 0 to act.
fn state(rule: GameRule) -> GameState {
    state_mode(rule, 0)
}

fn state_mode(rule: GameRule, game_mode: u8) -> GameState {
    let mut s = GameState::new(game_mode, false, Some(42), 0, rule);
    for (pid, p) in s.players.iter_mut().enumerate() {
        p.hand = noten(pid);
        p.nagashi_eligible = false;
    }
    s.current_player = 0;
    s.active_players = vec![0];
    s.phase = Phase::WaitAct;
    s.is_first_turn = false;
    s.turn_count = 8;
    s.drawn_tile = None;
    s
}

/// Give player `pid` a 14-tile hand whose last tile is the drawn tile.
fn give_turn(s: &mut GameState, pid: u8, mut hand: Vec<u8>, drawn: u8) {
    hand.push(drawn);
    s.players[pid as usize].hand = hand;
    s.current_player = pid;
    s.active_players = vec![pid];
    s.phase = Phase::WaitAct;
    s.drawn_tile = Some(drawn);
}

fn legal(s: &GameState, pid: u8) -> Vec<Action> {
    s._get_legal_actions_internal(pid)
}

fn has(actions: &[Action], kind: ActionType) -> bool {
    actions.iter().any(|a| a.action_type == kind)
}

fn find(s: &GameState, pid: u8, kind: ActionType) -> Action {
    legal(s, pid)
        .into_iter()
        .find(|a| a.action_type == kind)
        .unwrap_or_else(|| panic!("{kind:?} must be legal for player {pid}"))
}

fn act(s: &mut GameState, pid: u8, action: Action) {
    s.step(&HashMap::from([(pid, action)]));
    assert!(s.last_error.is_none(), "{:?}", s.last_error);
}

fn discard(s: &mut GameState, pid: u8, tile: u8) {
    act(
        s,
        pid,
        Action::new(ActionType::Discard, Some(tile), vec![], Some(pid)),
    );
}

fn events(s: &GameState) -> Vec<Value> {
    s.mjai_log
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect()
}

fn count_events(s: &GameState, kind: &str) -> usize {
    events(s).iter().filter(|e| e["type"] == kind).count()
}

fn scores(s: &GameState) -> [i32; 4] {
    std::array::from_fn(|i| s.players[i].score)
}

fn eval(
    hand: &str,
    melds: Vec<Meld>,
    win_tile: u8,
    cond: Conditions,
    dora: Vec<u8>,
    ura: Vec<u8>,
    rule: &GameRule,
) -> riichienv_core::types::WinResult {
    HandEvaluator::new(t(hand), melds).calc_with_rule(win_tile, dora, ura, Some(cond), rule)
}

fn riichi_ron() -> Conditions {
    Conditions {
        riichi: true,
        player_wind: Wind::South,
        ..Default::default()
    }
}

fn riichi_tsumo() -> Conditions {
    Conditions {
        tsumo: true,
        ..riichi_ron()
    }
}

// ---------------------------------------------------------------------------
// 1. Starting score / return score
// ---------------------------------------------------------------------------

#[test]
fn item01_starting_score_comes_from_rule() {
    for (rule, start) in [
        (GameRule::default_renmei(), 30000),
        (GameRule::default_saikouisen(), 30000),
        (GameRule::default_kyoukai(), 25000),
        (GameRule::default_wrc(), 30000),
        (GameRule::default_tenhou(), 25000),
        (GameRule::default_mjsoul(), 25000),
    ] {
        let s = GameState::new(2, true, Some(1), 0, rule);
        assert_eq!(scores(&s), [start; 4]);
    }
    let s = GameState::new(
        2,
        true,
        Some(1),
        0,
        GameRule {
            starting_score: 27000,
            ..GameRule::default_tenhou()
        },
    );
    assert_eq!(scores(&s), [27000; 4]);
}

// ---------------------------------------------------------------------------
// 2 / 30. Rank points and ties (see also ranking.rs unit tests)
// ---------------------------------------------------------------------------

#[test]
fn item02_item30_points_use_rule_uma_and_ties() {
    let mut s = state(GameRule::default_saikouisen());
    for (p, sc) in s.players.iter_mut().zip([40000, 30000, 30000, 20000]) {
        p.score = sc;
    }
    // Saikouisen splits ties: 2nd and 3rd share (+10 - 10) / 2.
    assert_eq!(s.points(), vec![40.0, 0.0, 0.0, -40.0]);
    assert_eq!(s.ranks(), vec![1, 2, 2, 4]);

    let mut s = state(GameRule::default_tenhou());
    for (p, sc) in s.players.iter_mut().zip([40000, 30000, 30000, 20000]) {
        p.score = sc;
    }
    // Tenhou: no rank points, ties go to the earlier seat.
    assert_eq!(s.points(), vec![10.0, 0.0, 0.0, -10.0]);
    assert_eq!(s.ranks(), vec![1, 2, 3, 4]);

    let mut s = state(GameRule::default_renmei());
    for (p, sc) in s.players.iter_mut().zip([45000, 29000, 26000, 20000]) {
        p.score = sc;
    }
    // Renmei, one player floating: +12 / -1 / -3 / -8.
    assert_eq!(s.points(), vec![27.0, -2.0, -7.0, -18.0]);
}

// ---------------------------------------------------------------------------
// 3. Red fives
// ---------------------------------------------------------------------------

#[test]
fn item03_red_fives_count_only_when_enabled() {
    let hand = "234m067p345s678s2z";
    let win = id(28, 1); // 2z
    let with_aka = eval(
        hand,
        vec![],
        win,
        riichi_tsumo(),
        vec![],
        vec![],
        &GameRule::default_tenhou(),
    );
    let without = eval(
        hand,
        vec![],
        win,
        riichi_tsumo(),
        vec![],
        vec![],
        &GameRule::default_renmei(),
    );
    assert!(with_aka.yaku.contains(&yaku::ID_AKADORA));
    assert!(!without.yaku.contains(&yaku::ID_AKADORA));
    assert_eq!(with_aka.han, without.han + 1);
}

// ---------------------------------------------------------------------------
// 4. Optional yaku: ippatsu, nagashi mangan, renhou
// ---------------------------------------------------------------------------

#[test]
fn item04_ippatsu_counts_only_when_enabled() {
    let cond = Conditions {
        ippatsu: true,
        ..riichi_tsumo()
    };
    let hand = "234m567p345s678s2z";
    let win = id(28, 1);
    let on = eval(
        hand,
        vec![],
        win,
        cond.clone(),
        vec![],
        vec![],
        &GameRule::default_saikouisen(),
    );
    let off = eval(
        hand,
        vec![],
        win,
        cond,
        vec![],
        vec![],
        &GameRule::default_renmei(),
    );
    assert!(on.yaku.contains(&yaku::ID_IPPATSU));
    assert!(!off.yaku.contains(&yaku::ID_IPPATSU));
    assert_eq!(on.han, off.han + 1);
}

#[test]
fn item04_nagashi_mangan_only_when_enabled() {
    for (rule, expect_nagashi) in [
        (GameRule::default_tenhou(), true),
        (GameRule::default_wrc(), false),
    ] {
        let mut s = state(rule);
        for p in &mut s.players {
            p.score = 30000;
        }
        s.players[1].nagashi_eligible = true;
        s.players[1].discards = t("19m19p19s");
        s._trigger_ryukyoku("exhaustive_draw");
        if expect_nagashi {
            // Non-dealer mangan tsumo: dealer pays 4000, others 2000.
            assert_eq!(scores(&s), [26000, 38000, 28000, 28000]);
        } else {
            // All noten: no payments.
            assert_eq!(scores(&s), [30000; 4]);
        }
    }
}

/// Dealer discards the winning tile of player 1 on the first turn.
fn renhou_position(rule: GameRule) -> GameState {
    let mut s = state(rule);
    s.is_first_turn = true;
    s.turn_count = 0;
    // No-yaku hand: East pair is a yakuhai pair, no tanyao, waits 1s/4s.
    s.players[1].hand = t("123m456p789s23s11z");
    let dealer = t("19m19p19s1234567z");
    give_turn(&mut s, 0, dealer, id(21, 3)); // 4s
    s
}

#[test]
fn item04_renhou_gives_a_yaku_when_enabled() {
    let mut s = renhou_position(GameRule::default_wrc());
    discard(&mut s, 0, id(21, 3));
    let claims = s.current_claims.get(&1).cloned().unwrap_or_default();
    assert!(has(&claims, ActionType::Ron), "renhou ron must be offered");
    act(
        &mut s,
        1,
        Action::new(ActionType::Ron, Some(id(21, 3)), vec![], Some(1)),
    );
    // WRC: renhou is 4 han; 4 han 40 fu with kiriage is a mangan.
    assert_eq!(s.win_results[&1].yaku, vec![yaku::ID_RENHOU]);
    assert_eq!(s.win_results[&1].han, 4);
    assert_eq!(scores(&s), [22000, 38000, 30000, 30000]);

    let mut s = renhou_position(GameRule::default_saikouisen());
    discard(&mut s, 0, id(21, 3));
    let claims = s.current_claims.get(&1).cloned().unwrap_or_default();
    assert!(!has(&claims, ActionType::Ron), "no yaku without renhou");
}

#[test]
fn item04_renhou_adds_to_the_other_yaku() {
    let cond = Conditions {
        renhou: true,
        player_wind: Wind::South,
        ..Default::default()
    };
    let with = |renhou| GameRule {
        renhou,
        ..GameRule::default_wrc()
    };
    // Tanyao + pinfu (2 han 30 fu), ron on 4s.
    let hand = "234m456p678s23s55p";
    let res = |rule: &GameRule| eval(hand, vec![], id(21, 3), cond.clone(), vec![], vec![], rule);

    let off = res(&with(Renhou::Disabled));
    assert_eq!((off.han, off.ron_agari), (2, 2000));

    // 2 + 4 = 6 han: haneman.
    let mangan = res(&with(Renhou::Mangan));
    assert_eq!(mangan.han, 6);
    assert!(mangan.yaku.contains(&yaku::ID_RENHOU) && mangan.yaku.contains(&yaku::ID_PINFU));
    assert_eq!(mangan.ron_agari, 12000);

    // 2 + 8 = 10 han: baiman.
    let baiman = res(&with(Renhou::Baiman));
    assert_eq!(baiman.han, 10);
    assert_eq!(baiman.ron_agari, 16000);

    // Dora add as well: 2 + 8 + 3 dora (indicator 4p, three 5p) reaches kazoe yakuman.
    let dora = vec![id(12, 0)];
    let kazoe = eval(
        hand,
        vec![],
        id(21, 3),
        cond.clone(),
        dora,
        vec![],
        &with(Renhou::Baiman),
    );
    assert_eq!(kazoe.han, 13);
    assert_eq!(kazoe.ron_agari, 32000);

    // Yakuman: regular yaku do not count, other yakuman combine.
    let yakuman = res(&with(Renhou::Yakuman));
    assert!(yakuman.yakuman);
    assert_eq!(yakuman.yaku, vec![yaku::ID_RENHOU]);
    assert_eq!(yakuman.ron_agari, 32000);
    // Tsuuiisou won by ron on a shanpon (no suuankou) plus renhou: two yakuman.
    let tsuuiisou = eval(
        "1112223335566z",
        vec![],
        id(32, 3),
        cond.clone(),
        vec![],
        vec![],
        &with(Renhou::Yakuman),
    );
    assert_eq!(tsuuiisou.han, 26);
    assert!(tsuuiisou.yaku.contains(&yaku::ID_TSUISO) && tsuuiisou.yaku.contains(&yaku::ID_RENHOU));

    // Renhou never applies to tsumo.
    let tsumo = Conditions {
        tsumo: true,
        ..cond
    };
    let res = eval(
        hand,
        vec![],
        id(21, 3),
        tsumo,
        vec![],
        vec![],
        &with(Renhou::Baiman),
    );
    assert!(!res.yaku.contains(&yaku::ID_RENHOU));
}

// ---------------------------------------------------------------------------
// 5. Ura dora
// ---------------------------------------------------------------------------

#[test]
fn item05_ura_dora_only_when_enabled() {
    let hand = "234m567p345s678s2z";
    let win = id(28, 1);
    // Ura indicator 1z points at 2z (the pair).
    let ura = vec![id(27, 0)];
    let on = eval(
        hand,
        vec![],
        win,
        riichi_tsumo(),
        vec![],
        ura.clone(),
        &GameRule::default_saikouisen(),
    );
    let off = eval(
        hand,
        vec![],
        win,
        riichi_tsumo(),
        vec![],
        ura,
        &GameRule::default_renmei(),
    );
    assert!(on.yaku.contains(&yaku::ID_URADORA));
    assert!(!off.yaku.contains(&yaku::ID_URADORA));

    assert_eq!(
        state(GameRule::default_tenhou())._get_ura_markers().len(),
        1
    );
    assert!(
        state(GameRule::default_renmei())
            ._get_ura_markers()
            .is_empty()
    );
}

// ---------------------------------------------------------------------------
// 6. Kan dora timing
// ---------------------------------------------------------------------------

fn kan_dora_counts(kan_dora: KanDora) -> (usize, usize, usize) {
    let rule = GameRule {
        kan_dora,
        ..GameRule::default_tenhou()
    };
    // Ankan by player 0.
    let mut s = state(rule);
    give_turn(&mut s, 0, t("111p23m456s789s11z"), id(9, 3));
    let kan = find(&s, 0, ActionType::Ankan);
    act(&mut s, 0, kan);
    let after_ankan = s.wall.dora_indicators.len();

    // Daiminkan by player 1 of player 0's discard.
    let mut s = state(rule);
    s.players[1].hand = t("222p345m678m99s11z");
    give_turn(&mut s, 0, noten(0), id(10, 3));
    discard(&mut s, 0, id(10, 3));
    let claim = s.current_claims[&1]
        .iter()
        .find(|a| a.action_type == ActionType::Daiminkan)
        .unwrap()
        .clone();
    act(&mut s, 1, claim);
    let after_daiminkan = s.wall.dora_indicators.len();
    let drawn = s.drawn_tile.unwrap();
    discard(&mut s, 1, drawn);
    (after_ankan, after_daiminkan, s.wall.dora_indicators.len())
}

#[test]
fn item06_kan_dora_timing() {
    assert_eq!(kan_dora_counts(KanDora::Disabled), (1, 1, 1));
    assert_eq!(kan_dora_counts(KanDora::Immediate), (2, 2, 2));
    // Tenhou: ankan immediately, open kans after the rinshan draw.
    assert_eq!(kan_dora_counts(KanDora::Delayed), (2, 1, 2));
}

// ---------------------------------------------------------------------------
// 7. Riichi without a remaining draw
// ---------------------------------------------------------------------------

#[test]
fn item07_riichi_without_draw() {
    let can_riichi = |mode: RiichiWithoutDraw, drawable: u8| {
        let mut s = state(GameRule {
            riichi_without_draw: mode,
            ..GameRule::default_tenhou()
        });
        give_turn(&mut s, 0, t("234m567p345s678s2z"), id(33, 0));
        s.wall.drawable_count = drawable;
        has(&legal(&s, 0), ActionType::Riichi)
    };
    assert!(can_riichi(RiichiWithoutDraw::Forbidden, 4));
    assert!(!can_riichi(RiichiWithoutDraw::Forbidden, 3));
    assert!(can_riichi(RiichiWithoutDraw::ExceptHoutei, 1));
    assert!(!can_riichi(RiichiWithoutDraw::ExceptHoutei, 0));
    assert!(can_riichi(RiichiWithoutDraw::Allowed, 0));
    assert_eq!(
        GameRule::default_renmei().riichi_without_draw,
        RiichiWithoutDraw::ExceptHoutei
    );
    assert_eq!(
        GameRule::default_wrc().riichi_without_draw,
        RiichiWithoutDraw::Allowed
    );
}

// ---------------------------------------------------------------------------
// 8. Ankan after riichi
// ---------------------------------------------------------------------------

/// Whether a riichi player with `hand13` may ankan after drawing `drawn`.
fn riichi_ankan(rule: GameRule, hand13: Vec<u8>, drawn: u8) -> bool {
    let mut s = state(rule);
    give_turn(&mut s, 0, hand13, drawn);
    s.players[0].riichi_declared = true;
    has(&legal(&s, 0), ActionType::Ankan)
}

fn mpsz(counts: [u8; 9], honors: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, &c) in counts.iter().enumerate() {
        out.extend((0..c).map(|copy| id(i as u8, copy)));
    }
    out.extend(t(honors));
    out
}

#[test]
fn item08_riichi_ankan_conditions() {
    let presets = [
        ("renmei", GameRule::default_renmei()),
        ("saikouisen", GameRule::default_saikouisen()),
        ("kyoukai", GameRule::default_kyoukai()),
        ("wrc", GameRule::default_wrc()),
        ("tenhou", GameRule::default_tenhou()),
    ];
    // (hand, drawn tile, allowed per preset in the order above)
    let cases = [
        // 6888999m: kan 9m keeps the waits (6/7m) and the composition.
        (
            mpsz([0, 0, 0, 0, 0, 1, 0, 3, 3], "111222z"),
            id(8, 3),
            [true; 5],
        ),
        // 7888999m: kan 8m changes the waits (7/8/9m -> 7/8m).
        (
            mpsz([0, 0, 0, 0, 0, 0, 1, 3, 3], "111222z"),
            id(7, 3),
            [false; 5],
        ),
        // 6678999m: kan 9m keeps the waits (6/9m) but 666+789+99 disappears.
        (
            mpsz([0, 0, 0, 0, 0, 2, 1, 1, 3], "111222z"),
            id(8, 3),
            [false, false, false, false, true],
        ),
        // 1123456788999m: kan 9m keeps waits and composition but loses chuuren
        // (a yaku) on the 1m wait, which only renmei forbids.
        (
            mpsz([2, 1, 1, 1, 1, 1, 1, 2, 3], ""),
            id(8, 3),
            [false, true, true, true, true],
        ),
    ];
    for (hand, drawn, expected) in cases {
        for ((name, rule), want) in presets.iter().zip(expected) {
            assert_eq!(
                riichi_ankan(*rule, hand.clone(), drawn),
                want,
                "{name}: hand {hand:?} drawn {drawn}"
            );
        }
    }

    // riichi_ankan off: never.
    let off = GameRule {
        riichi_ankan: false,
        ..GameRule::default_tenhou()
    };
    assert!(!riichi_ankan(
        off,
        mpsz([0, 0, 0, 0, 0, 1, 0, 3, 3], "111222z"),
        id(8, 3)
    ));

    // drawn_tile_only: a quad held from before riichi needs the flag off.
    let loose = GameRule {
        riichi_ankan: true,
        riichi_ankan_drawn_tile_only: false,
        riichi_ankan_keep_mentsu: false,
        riichi_ankan_keep_waits: false,
        riichi_ankan_keep_yaku: false,
        ..GameRule::default_tenhou()
    };
    let held = t("1111234m456p789p");
    assert!(riichi_ankan(loose, held.clone(), id(26, 0)));
    let drawn_only = GameRule {
        riichi_ankan_drawn_tile_only: true,
        ..loose
    };
    assert!(!riichi_ankan(drawn_only, held, id(26, 0)));
}

// ---------------------------------------------------------------------------
// 9. Passing on a win after riichi
// ---------------------------------------------------------------------------

#[test]
fn item09_riichi_skip_win() {
    let forced = GameRule {
        riichi_skip_win: false,
        ..GameRule::default_tenhou()
    };
    for (rule, can_skip) in [(GameRule::default_tenhou(), true), (forced, false)] {
        // Tsumo.
        let mut s = state(rule);
        give_turn(&mut s, 0, t("234m567p345s678s2z"), id(28, 1));
        s.players[0].riichi_declared = true;
        let acts = legal(&s, 0);
        assert!(has(&acts, ActionType::Tsumo));
        assert_eq!(has(&acts, ActionType::Discard), can_skip);

        // Ron.
        let mut s = state(rule);
        s.players[1].hand = t("234m567p345s678s2z");
        s.players[1].riichi_declared = true;
        give_turn(&mut s, 0, noten(0), id(28, 1));
        discard(&mut s, 0, id(28, 1));
        let acts = legal(&s, 1);
        assert!(has(&acts, ActionType::Ron));
        assert_eq!(has(&acts, ActionType::Pass), can_skip);
        // Leaving the response out passes only when skipping is allowed.
        s.step(&HashMap::new());
        assert_eq!(s.win_results.contains_key(&1), !can_skip);
    }
    // Passing on a ron after riichi leaves permanent furiten (all presets).
    let mut s = state(GameRule::default_renmei());
    s.players[1].hand = t("234m567p345s678s2z");
    s.players[1].riichi_declared = true;
    give_turn(&mut s, 0, noten(0), id(28, 1));
    discard(&mut s, 0, id(28, 1));
    act(
        &mut s,
        1,
        Action::new(ActionType::Pass, None, vec![], Some(1)),
    );
    assert!(s.players[1].missed_agari_riichi);
}

// ---------------------------------------------------------------------------
// 10. Kuitan
// ---------------------------------------------------------------------------

#[test]
fn item10_kuitan() {
    let melds = vec![pon(1, 0)]; // 222m called
    let cond = Conditions {
        player_wind: Wind::South,
        ..Default::default()
    };
    let hand = "345p678s456s5p";
    let on = eval(
        hand,
        melds.clone(),
        id(13, 3),
        cond.clone(),
        vec![],
        vec![],
        &GameRule::default_tenhou(),
    );
    let no_kuitan = GameRule {
        kuitan: false,
        ..GameRule::default_tenhou()
    };
    let off = eval(hand, melds, id(13, 3), cond, vec![], vec![], &no_kuitan);
    assert!(on.is_win && on.yaku.contains(&yaku::ID_TANYAO));
    assert!(!off.is_win);
}

// ---------------------------------------------------------------------------
// 11. Atozuke
// ---------------------------------------------------------------------------

#[test]
fn item11_atozuke() {
    let no_atozuke = GameRule {
        atozuke: false,
        ..GameRule::default_tenhou()
    };
    for (rule, allowed) in [(GameRule::default_tenhou(), true), (no_atozuke, false)] {
        let mut s = state(rule);
        // Open hand with a 2m / chun shanpon: only chun gives a yaku.
        s.players[1].melds = vec![pon(13, 0)];
        s.players[1].hand = t("234m678s22m77z");
        let (claims, _) = s._get_claim_actions_for_player(1, 0, id(33, 3));
        assert_eq!(has(&claims, ActionType::Ron), allowed);
    }
    // A closed hand is unaffected.
    let mut s = state(no_atozuke);
    s.players[1].hand = t("234m678s567p22m77z");
    let (claims, _) = s._get_claim_actions_for_player(1, 0, id(33, 3));
    assert!(has(&claims, ActionType::Ron));
}

// ---------------------------------------------------------------------------
// 12. Temporary furiten
// ---------------------------------------------------------------------------

#[test]
fn item12_doujun_furiten() {
    let off = GameRule {
        doujun_furiten: false,
        ..GameRule::default_tenhou()
    };
    for (rule, furiten) in [(GameRule::default_tenhou(), true), (off, false)] {
        let mut s = state(rule);
        // Player 3 waits on hatsu (yakuhai) or 2z in a shanpon.
        s.players[3].hand = t("234m567p345s66z22z");
        give_turn(&mut s, 0, noten(0), id(32, 3));
        discard(&mut s, 0, id(32, 3));
        assert!(has(&s.current_claims[&3], ActionType::Ron));
        act(
            &mut s,
            3,
            Action::new(ActionType::Pass, None, vec![], Some(3)),
        );
        assert_eq!(s.players[3].missed_agari_doujun, furiten);
        // Another hatsu later in the same go-around.
        let (claims, _) = s._get_claim_actions_for_player(3, 1, id(32, 2));
        assert_eq!(has(&claims, ActionType::Ron), !furiten);
    }
}

// ---------------------------------------------------------------------------
// 13. Kuikae
// ---------------------------------------------------------------------------

#[test]
fn item13_kuikae() {
    let allowed = GameRule {
        kuikae_forbidden: false,
        ..GameRule::default_tenhou()
    };
    for (rule, can_pon) in [(GameRule::default_tenhou(), false), (allowed, true)] {
        let mut s = state(rule);
        // Three 5m left after three calls: pon of 5m leaves only 5m to discard.
        s.players[1].melds = vec![pon(27, 0), pon(28, 0), pon(29, 0)];
        s.players[1].hand = vec![id(4, 1), id(4, 2), id(4, 3)];
        let (claims, _) = s._get_claim_actions_for_player(1, 0, id(4, 0));
        assert_eq!(has(&claims, ActionType::Pon), can_pon);
    }
    // After a chi with kuikae allowed, the suji tile may be discarded.
    let mut s = state(allowed);
    s.players[1].hand = t("23m4m456p789p111s9s");
    give_turn(&mut s, 0, noten(0), id(0, 3));
    discard(&mut s, 0, id(0, 3));
    let chi = s.current_claims[&1]
        .iter()
        .find(|a| a.action_type == ActionType::Chi)
        .unwrap()
        .clone();
    act(&mut s, 1, chi);
    assert!(s.players[1].forbidden_discards.is_empty());
    assert!(
        legal(&s, 1)
            .iter()
            .any(|a| a.action_type == ActionType::Discard && a.tile.map(|x| x / 4) == Some(3))
    );
}

// ---------------------------------------------------------------------------
// 14. Multiple ron
// ---------------------------------------------------------------------------

/// Player 0 discards the 5z every other player waits on (tanki, riichi).
fn multi_ron(rule: GameRule, claimants: &[u8]) -> GameState {
    let mut s = state(rule);
    for pid in 1..4u8 {
        let mut hand = t("123m456p789s234s");
        hand.push(id(31, pid - 1));
        s.players[pid as usize].hand = hand;
        s.players[pid as usize].riichi_declared = true;
    }
    give_turn(&mut s, 0, noten(0), id(31, 3));
    discard(&mut s, 0, id(31, 3));
    let acts: HashMap<u8, Action> = (1..4u8)
        .map(|pid| {
            let kind = if claimants.contains(&pid) {
                ActionType::Ron
            } else {
                ActionType::Pass
            };
            let tile = (kind == ActionType::Ron).then_some(id(31, 3));
            (pid, Action::new(kind, tile, vec![], Some(pid)))
        })
        .collect();
    s.step(&acts);
    assert!(s.last_error.is_none());
    s
}

#[test]
fn item14_multiple_ron() {
    let rule = |m| GameRule {
        multiple_ron: m,
        ..GameRule::default_tenhou()
    };
    // Head bump: only the closest claimant (player 2 is closer than 3).
    let s = multi_ron(rule(MultipleRon::Atamahane), &[2, 3]);
    assert_eq!(count_events(&s, "hora"), 1);
    assert!(s.win_results.contains_key(&2));
    let s = multi_ron(rule(MultipleRon::Atamahane), &[1, 2, 3]);
    assert_eq!(count_events(&s, "hora"), 1);
    assert!(s.win_results.contains_key(&1));

    // Double ron: two winners, three claims abort.
    let s = multi_ron(rule(MultipleRon::DoubleRon), &[2, 3]);
    assert_eq!(count_events(&s, "hora"), 2);
    let s = multi_ron(rule(MultipleRon::DoubleRon), &[1, 2, 3]);
    assert_eq!(count_events(&s, "hora"), 0);
    assert!(events(&s).iter().any(|e| e["reason"] == "sanchaho"));

    // Triple ron.
    let s = multi_ron(rule(MultipleRon::TripleRon), &[1, 2, 3]);
    assert_eq!(count_events(&s, "hora"), 3);
}

// ---------------------------------------------------------------------------
// 15. Abortive draws
// ---------------------------------------------------------------------------

#[test]
fn item15_kyuushu_kyuuhai() {
    for (rule, offered) in [
        (GameRule::default_tenhou(), true),
        (GameRule::default_renmei(), false),
    ] {
        let mut s = state(rule);
        s.is_first_turn = true;
        s.turn_count = 0;
        give_turn(&mut s, 0, t("19m19p19s1234z556m"), id(14, 0));
        assert_eq!(has(&legal(&s, 0), ActionType::KyushuKyuhai), offered);
    }
}

#[test]
fn item15_suufon_renda() {
    for (rule, aborts) in [
        (GameRule::default_tenhou(), true),
        (GameRule::default_saikouisen(), false),
    ] {
        let mut s = state(rule);
        s.is_first_turn = true;
        s.turn_count = 0;
        for pid in 0..4u8 {
            let east = id(27, pid);
            let mut hand = noten(pid as usize);
            hand.retain(|&x| x / 4 != 27);
            hand.truncate(12);
            hand.push(east);
            let drawn = s.drawn_tile.unwrap_or(id(14, 0));
            s.players[pid as usize].hand = hand;
            s.players[pid as usize].hand.push(drawn);
            s.drawn_tile = Some(drawn);
            discard(&mut s, pid, east);
        }
        let aborted = events(&s).iter().any(|e| e["reason"] == "sufuurenta");
        assert_eq!(aborted, aborts);
    }
}

#[test]
fn item15_suucha_riichi() {
    for (rule, aborts) in [
        (GameRule::default_tenhou(), true),
        (GameRule::default_kyoukai(), false),
    ] {
        let mut s = state(rule);
        for pid in 1..4 {
            s.players[pid].riichi_declared = true;
        }
        give_turn(&mut s, 0, t("234m567p345s678s2z"), id(33, 0));
        act(
            &mut s,
            0,
            Action::new(ActionType::Riichi, None, vec![], Some(0)),
        );
        discard(&mut s, 0, id(33, 0));
        let aborted = events(&s).iter().any(|e| e["reason"] == "suucha_riichi");
        assert_eq!(aborted, aborts);
        assert_eq!(s.is_done, aborts);
    }
}

#[test]
fn item15_suukan_sanra() {
    for (rule, aborts) in [
        (GameRule::default_tenhou(), true),
        (GameRule::default_wrc(), false),
    ] {
        let mut s = state(rule);
        s.players[0].melds = vec![ankan(9), ankan(10)];
        s.players[1].melds = vec![ankan(11), ankan(12)];
        s.players[0].hand = t("234m678m55s");
        s.players[1].hand = t("234s678s1z");
        give_turn(&mut s, 0, t("234m678m5s"), id(30, 0));
        discard(&mut s, 0, id(30, 0));
        let aborted = events(&s).iter().any(|e| e["reason"] == "suukansansen");
        assert_eq!(aborted, aborts);
        // Without the abortive draw the hand continues, but no fifth kan.
        if !aborts {
            assert!(!s.is_done);
            assert_eq!(s.current_player, 1);
        }
    }
}

// ---------------------------------------------------------------------------
// 16. Kiriage mangan
// ---------------------------------------------------------------------------

#[test]
fn item16_kiriage_mangan() {
    let opts = |kiriage_mangan| ScoreOptions {
        kiriage_mangan,
        honba_points: 300,
    };
    let ron =
        |han, fu, oya, k| calculate_score_with_options(han, fu, oya, false, 0, 4, opts(k)).pay_ron;
    assert_eq!(ron(4, 30, false, false), 7700);
    assert_eq!(ron(4, 30, true, false), 11600);
    assert_eq!(ron(4, 30, false, true), 8000);
    assert_eq!(ron(4, 30, true, true), 12000);
    assert_eq!(ron(3, 60, false, true), 8000);
    assert_eq!(ron(3, 60, false, false), 7700);
}

// ---------------------------------------------------------------------------
// 17. Fu of a double wind pair
// ---------------------------------------------------------------------------

#[test]
fn item17_double_wind_pair_fu() {
    // Dealer in the East round, East pair, concealed 111s, ryanmen on 6p/9p.
    let cond = Conditions {
        riichi: true,
        player_wind: Wind::East,
        round_wind: Wind::East,
        ..Default::default()
    };
    let hand = "111s234m567p78p11z";
    // 20 + 10 (menzen ron) + 8 (111s) + pair: 4 -> 42 -> 50, 2 -> 40.
    let four = eval(
        hand,
        vec![],
        id(17, 0),
        cond.clone(),
        vec![],
        vec![],
        &GameRule::default_tenhou(),
    );
    let two = eval(
        hand,
        vec![],
        id(17, 0),
        cond,
        vec![],
        vec![],
        &GameRule::default_renmei(),
    );
    assert_eq!(four.fu, 50);
    assert_eq!(two.fu, 40);
}

// ---------------------------------------------------------------------------
// 18. Tsumo fu for rinshan kaihou
// ---------------------------------------------------------------------------

#[test]
fn item18_rinshan_tsumo_fu() {
    let cond = Conditions {
        tsumo: true,
        rinshan: true,
        player_wind: Wind::South,
        ..Default::default()
    };
    let melds = vec![ankan(1)]; // 2222m: 16 fu
    let hand = "333p456s78s99p";
    // 20 + 16 + 4 (333p) + tsumo 2 = 42 -> 50; without the tsumo fu 40.
    let with_fu = eval(
        hand,
        melds.clone(),
        id(23, 0),
        cond.clone(),
        vec![],
        vec![],
        &GameRule::default_tenhou(),
    );
    let no_fu = GameRule {
        rinshan_tsumo_fu: false,
        ..GameRule::default_tenhou()
    };
    let without = eval(hand, melds, id(23, 0), cond, vec![], vec![], &no_fu);
    assert!(with_fu.yaku.contains(&yaku::ID_RINSHAN));
    assert_eq!(with_fu.fu, 50);
    assert_eq!(without.fu, 40);
}

// ---------------------------------------------------------------------------
// 19. Kazoe yakuman
// ---------------------------------------------------------------------------

#[test]
fn item19_kazoe_yakuman() {
    // Riichi + chinitsu + ryanpeikou + pinfu + tanyao = 12, two dora (8m) = 14 han.
    let hand = "234234567567m8m";
    let dora = vec![id(6, 0)];
    let on = eval(
        hand,
        vec![],
        id(7, 3),
        riichi_ron(),
        dora.clone(),
        vec![],
        &GameRule::default_wrc(),
    );
    let off = eval(
        hand,
        vec![],
        id(7, 3),
        riichi_ron(),
        dora,
        vec![],
        &GameRule::default_saikouisen(),
    );
    assert_eq!(on.han, 14);
    assert!(!on.yakuman);
    assert_eq!(on.ron_agari, 32000);
    assert_eq!(off.ron_agari, 24000);
}

// ---------------------------------------------------------------------------
// 20. Double yakuman
// ---------------------------------------------------------------------------

#[test]
fn item20_double_yakuman_and_limit() {
    // Tsuuiisou + daisuushii + suuankou tanki.
    let hand = "1112223334445z";
    let cond = Conditions {
        tsumo: true,
        player_wind: Wind::South,
        ..Default::default()
    };
    let han =
        |rule: &GameRule| eval(hand, vec![], id(31, 3), cond.clone(), vec![], vec![], rule).han;
    assert_eq!(han(&GameRule::default_mjsoul()), 65); // 1 + 2 + 2
    assert_eq!(han(&GameRule::default_tenhou()), 39); // single doubles off
    assert_eq!(han(&GameRule::default_renmei()), 39);
    let capped = GameRule {
        yakuman_limit: 4,
        ..GameRule::default_mjsoul()
    };
    assert_eq!(han(&capped), 52);
    let capped = GameRule {
        yakuman_limit: 2,
        ..GameRule::default_tenhou()
    };
    assert_eq!(han(&capped), 26);

    // Kokushi thirteen-sided wait.
    let kokushi = "19m19p19s1234567z";
    let k = |rule: &GameRule| {
        eval(
            kokushi,
            vec![],
            id(0, 3),
            cond.clone(),
            vec![],
            vec![],
            rule,
        )
        .han
    };
    assert_eq!(k(&GameRule::default_mjsoul()), 26);
    assert_eq!(k(&GameRule::default_wrc()), 13);
}

// ---------------------------------------------------------------------------
// 21. Pao
// ---------------------------------------------------------------------------

#[test]
fn item21_daisangen_pao() {
    for (rule, liable) in [
        (GameRule::default_renmei(), true),
        (GameRule::default_saikouisen(), false),
    ] {
        let mut s = state(rule);
        s.players[1].melds = vec![pon(31, 2), pon(32, 3)];
        s.players[1].hand = t("77z234m56p");
        give_turn(&mut s, 0, noten(0), id(33, 3));
        discard(&mut s, 0, id(33, 3));
        let p = s.current_claims[&1]
            .iter()
            .find(|a| a.action_type == ActionType::Pon)
            .unwrap()
            .clone();
        act(&mut s, 1, p);
        assert_eq!(
            s.players[1].pao.get(&(yaku::ID_DAISANGEN as u8)) == Some(&0),
            liable
        );
    }
}

#[test]
fn item21_suukantsu_pao_pays_full_tsumo() {
    for (rule, liable) in [
        (GameRule::default_renmei(), true),
        (GameRule::default_tenhou(), false),
    ] {
        let mut s = state(rule);
        for p in &mut s.players {
            p.score = 30000;
        }
        s.players[1].melds = vec![ankan(0), ankan(3), ankan(6)];
        s.players[1].hand = vec![id(10, 0), id(10, 1), id(10, 2), id(26, 0)];
        give_turn(&mut s, 0, noten(0), id(10, 3));
        discard(&mut s, 0, id(10, 3));
        // The rinshan tile completes the 9s tanki.
        s.wall.tiles[0] = id(26, 1);
        let kan = s.current_claims[&1]
            .iter()
            .find(|a| a.action_type == ActionType::Daiminkan)
            .unwrap()
            .clone();
        act(&mut s, 1, kan);
        assert_eq!(
            s.players[1].pao.contains_key(&(yaku::ID_SUKANTSU as u8)),
            liable
        );
        let tsumo = find(&s, 1, ActionType::Tsumo);
        act(&mut s, 1, tsumo);
        assert!(s.win_results[&1].yaku.contains(&yaku::ID_SUKANTSU));
        if liable {
            assert_eq!(scores(&s), [-2000, 62000, 30000, 30000]);
        } else {
            assert_eq!(scores(&s), [14000, 62000, 22000, 22000]);
        }
    }
}

/// Player 1 holds haku and hatsu pons and pons player 0's chun (liable for
/// daisangen), waiting on 2z for daisangen + tsuuiisou.
fn daisangen_tsuuiisou_wait(rule: GameRule) -> GameState {
    let mut s = state(rule);
    for p in &mut s.players {
        p.score = 30000;
    }
    s.players[1].melds = vec![pon(31, 2), pon(32, 3)];
    s.players[1].hand = vec![
        id(33, 1),
        id(33, 2),
        id(27, 1),
        id(27, 2),
        id(27, 3),
        id(28, 1),
        id(29, 1),
    ];
    give_turn(&mut s, 0, noten(0), id(33, 3));
    discard(&mut s, 0, id(33, 3));
    let p = s.current_claims[&1]
        .iter()
        .find(|a| a.action_type == ActionType::Pon)
        .unwrap()
        .clone();
    act(&mut s, 1, p);
    discard(&mut s, 1, id(29, 1));
    assert_eq!(s.players[1].pao.get(&(yaku::ID_DAISANGEN as u8)), Some(&0));
    s
}

#[test]
fn item21_liable_player_pays_only_the_liable_yakuman() {
    // Every four-player rule pays as MJSoul, Tenhou included.
    for rule in [GameRule::default_tenhou(), GameRule::default_mjsoul()] {
        // Tsumo: player 0 pays daisangen (32,000) and, as the dealer, 16,000 of tsuuiisou.
        let mut s = daisangen_tsuuiisou_wait(rule);
        let hand = vec![id(27, 1), id(27, 2), id(27, 3), id(28, 1)];
        give_turn(&mut s, 1, hand, id(28, 3));
        let tsumo = find(&s, 1, ActionType::Tsumo);
        act(&mut s, 1, tsumo);
        assert_eq!(s.win_results[&1].han, 26);
        assert_eq!(scores(&s), [-18000, 94000, 22000, 22000]);

        // Ron by player 2: players 0 and 2 split daisangen, player 2 pays tsuuiisou.
        let mut s = daisangen_tsuuiisou_wait(rule);
        give_turn(&mut s, 2, noten(2), id(28, 3));
        discard(&mut s, 2, id(28, 3));
        let ron = s.current_claims[&1]
            .iter()
            .find(|a| a.action_type == ActionType::Ron)
            .unwrap()
            .clone();
        act(&mut s, 1, ron);
        assert_eq!(scores(&s), [14000, 94000, -18000, 30000]);
    }
}

// ---------------------------------------------------------------------------
// 22. Ron on an ankan for kokushi
// ---------------------------------------------------------------------------

#[test]
fn item22_kokushi_ankan_ron() {
    for (rule, offered) in [
        (GameRule::default_mjsoul(), true),
        (GameRule::default_wrc(), false),
    ] {
        let mut s = state(rule);
        s.players[1].hand = t("9m19p19s12345677z");
        give_turn(&mut s, 0, t("111m234p567p88s99s"), id(0, 3));
        let kan = find(&s, 0, ActionType::Ankan);
        act(&mut s, 0, kan);
        assert_eq!(
            s.phase == Phase::WaitResponse && s.active_players == vec![1],
            offered
        );
    }
}

// ---------------------------------------------------------------------------
// 23. Noten penalty and formal tenpai
// ---------------------------------------------------------------------------

#[test]
fn item23_noten_penalty_amount() {
    let rule = GameRule {
        noten_penalty: 1500,
        ..GameRule::default_wrc()
    };
    let mut s = state(rule);
    s.players[1].hand = t("234m567p345s678s2z");
    s._trigger_ryukyoku("exhaustive_draw");
    assert_eq!(scores(&s), [29500, 31500, 29500, 29500]);
}

#[test]
fn item23_formal_tenpai() {
    let no_formal = GameRule {
        formal_tenpai: false,
        ..GameRule::default_wrc()
    };
    for (rule, tenpai) in [(GameRule::default_wrc(), true), (no_formal, false)] {
        let mut s = state(rule);
        // Open hand with no yaku on any wait (3s/6s), East pair for a South seat.
        s.players[1].melds = vec![pon(17, 0)];
        s.players[1].hand = t("234m678s45s11z");
        s._trigger_ryukyoku("exhaustive_draw");
        if tenpai {
            assert_eq!(scores(&s), [29000, 33000, 29000, 29000]);
        } else {
            assert_eq!(scores(&s), [30000; 4]);
        }
    }
}

// ---------------------------------------------------------------------------
// 24. Renchan condition
// ---------------------------------------------------------------------------

#[test]
fn item24_renchan_on_abortive_draw() {
    let no_renchan = GameRule {
        renchan_on_abortive_draw: false,
        ..GameRule::default_tenhou()
    };
    for (rule, next_oya) in [(GameRule::default_tenhou(), 0), (no_renchan, 1)] {
        let mut s = state_mode(rule, 2);
        s.is_first_turn = true;
        s.turn_count = 0;
        give_turn(&mut s, 0, t("19m19p19s1234z556m"), id(14, 0));
        act(
            &mut s,
            0,
            Action::new(ActionType::KyushuKyuhai, None, vec![], Some(0)),
        );
        assert_eq!(s.oya, next_oya);
        assert_eq!(s.honba, 1);
    }
}

// ---------------------------------------------------------------------------
// 25. Honba value
// ---------------------------------------------------------------------------

#[test]
fn item25_honba_points() {
    let opts = |honba_points| ScoreOptions {
        kiriage_mangan: false,
        honba_points,
    };
    let s = calculate_score_with_options(5, 30, false, false, 2, 4, opts(300));
    assert_eq!(s.pay_ron, 8000 + 600);
    let s = calculate_score_with_options(5, 30, false, false, 2, 4, opts(1500));
    assert_eq!(s.pay_ron, 8000 + 3000);
    let s = calculate_score_with_options(5, 30, false, true, 2, 4, opts(1500));
    assert_eq!(
        (s.pay_tsumo_oya, s.pay_tsumo_ko),
        (4000 + 1000, 2000 + 1000)
    );

    let rule = GameRule {
        honba_points: 1500,
        ..GameRule::default_tenhou()
    };
    let cond = Conditions {
        honba: 1,
        ..riichi_ron()
    };
    let res = eval(
        "234m567p345s678s2z",
        vec![],
        id(28, 1),
        cond,
        vec![],
        vec![],
        &rule,
    );
    let base = eval(
        "234m567p345s678s2z",
        vec![],
        id(28, 1),
        riichi_ron(),
        vec![],
        vec![],
        &rule,
    );
    assert_eq!(res.ron_agari, base.ron_agari + 1500);
}

// ---------------------------------------------------------------------------
// 26-29. End of game
// ---------------------------------------------------------------------------

/// Half game positioned at South 4 (dealer = seat 3) with the given scores.
fn all_last(rule: GameRule, sc: [i32; 4], sticks: u32) -> GameState {
    let mut s = state_mode(rule, 2);
    s.round_wind = 1;
    s.oya = 3;
    s.kyoku_idx = 3;
    s.riichi_sticks = sticks;
    for (p, v) in s.players.iter_mut().zip(sc) {
        p.score = v;
    }
    s
}

#[test]
fn item26_agari_yame() {
    let sc = [25000, 25000, 20000, 50000];
    let mut s = all_last(GameRule::default_tenhou(), sc, 0);
    s._initialize_next_round(true, false);
    assert!(s.is_done, "dealer top above the return score stops");

    let mut s = all_last(GameRule::default_renmei(), sc, 0);
    s._initialize_next_round(true, false);
    assert!(!s.is_done, "no agari-yame: the dealer continues");
    assert_eq!((s.round_wind, s.oya, s.honba), (1, 3, 1));
}

#[test]
fn item27_tobi() {
    for (rule, ends) in [
        (GameRule::default_tenhou(), true),
        (GameRule::default_kyoukai(), false),
    ] {
        let mut s = state_mode(rule, 2);
        for (p, v) in s.players.iter_mut().zip([-1000, 41000, 30000, 30000]) {
            p.score = v;
        }
        s._initialize_next_round(false, false);
        assert_eq!(s.is_done, ends);
    }
}

#[test]
fn item28_nishi_iri() {
    let sc = [26000, 25000, 25000, 24000];
    let mut s = all_last(GameRule::default_tenhou(), sc, 0);
    s._initialize_next_round(false, false);
    assert!(!s.is_done, "nobody reached the return score: west round");
    assert_eq!((s.round_wind, s.oya), (2, 0));

    let rule = GameRule {
        starting_score: 25000,
        ..GameRule::default_saikouisen()
    };
    let mut s = all_last(rule, sc, 0);
    s._initialize_next_round(false, false);
    assert!(s.is_done, "no west round");

    // Tonpuusen: the same flag decides the south round.
    let mut s = state_mode(GameRule::default_tenhou(), 1);
    s.oya = 3;
    s.kyoku_idx = 3;
    s._initialize_next_round(false, false);
    assert!(!s.is_done);
    assert_eq!((s.round_wind, s.oya), (1, 0));
}

#[test]
fn item29_leftover_deposit() {
    let sc = [35000, 25000, 20000, 18000];
    let mut s = all_last(GameRule::default_tenhou(), sc, 2);
    s._initialize_next_round(false, false);
    assert!(s.is_done);
    assert_eq!(scores(&s), [37000, 25000, 20000, 18000]);
    assert_eq!(s.riichi_sticks, 0);

    let mut s = all_last(GameRule::default_wrc(), sc, 2);
    s._initialize_next_round(false, false);
    assert!(s.is_done);
    assert_eq!(scores(&s), sc);
    assert_eq!(s.riichi_sticks, 2, "nobody receives the deposit");
}

// ---------------------------------------------------------------------------
// Han of each yaku in a win result
// ---------------------------------------------------------------------------

fn han_by_yaku(res: &riichienv_core::types::WinResult) -> HashMap<u32, u32> {
    assert_eq!(res.yaku.len(), res.yaku_han.len());
    res.yaku
        .iter()
        .copied()
        .zip(res.yaku_han.iter().copied())
        .collect()
}

#[test]
fn win_result_gives_the_han_of_each_yaku() {
    let tenhou = GameRule::default_tenhou();
    // Riichi, tanyao, pinfu, three dora (indicator 4p) and a red 5p, ron on 4s.
    let res = eval(
        "234m406p678s23s55p",
        vec![],
        id(21, 3),
        riichi_ron(),
        vec![id(12, 0)],
        vec![],
        &tenhou,
    );
    let expected = HashMap::from([
        (yaku::ID_RIICHI, 1),
        (yaku::ID_TANYAO, 1),
        (yaku::ID_PINFU, 1),
        (yaku::ID_DORA, 3),
        (yaku::ID_AKADORA, 1),
    ]);
    assert_eq!(han_by_yaku(&res), expected);
    assert_eq!(res.han, 7);

    // Open hand: haku, ittsu and honitsu lose a han (honitsu 2, ittsu 1).
    let res = eval(
        "123m456m789m1z",
        vec![pon(31, 1)],
        id(27, 3),
        Conditions {
            player_wind: Wind::South,
            ..Default::default()
        },
        vec![],
        vec![],
        &tenhou,
    );
    let expected = HashMap::from([
        (yaku::ID_HAKU, 1),
        (yaku::ID_ITTSU, 1),
        (yaku::ID_HONITSU, 2),
    ]);
    assert_eq!(han_by_yaku(&res), expected);
    assert_eq!(res.han, 4);

    // A yakuman counts 13 for each time the rule values it.
    let tanki = |rule: &GameRule| {
        let res = eval(
            "111m222m333m444p5p",
            vec![],
            id(13, 3),
            Conditions {
                player_wind: Wind::South,
                ..Default::default()
            },
            vec![],
            vec![],
            rule,
        );
        han_by_yaku(&res)[&yaku::ID_SUANKO_TANKI]
    };
    assert_eq!(tanki(&tenhou), 13);
    assert_eq!(tanki(&GameRule::default_mjsoul()), 26);

    // Renhou of 4 or 8 han.
    let cond = Conditions {
        renhou: true,
        player_wind: Wind::South,
        ..Default::default()
    };
    for (renhou, han) in [(Renhou::Mangan, 4), (Renhou::Baiman, 8)] {
        let rule = GameRule {
            renhou,
            ..GameRule::default_wrc()
        };
        let res = eval(
            "234m456p678s23s55p",
            vec![],
            id(21, 3),
            cond.clone(),
            vec![],
            vec![],
            &rule,
        );
        assert_eq!(han_by_yaku(&res)[&yaku::ID_RENHOU], han);
        assert_eq!(res.yaku_han.iter().sum::<u32>(), res.han);
    }
}

//! A ron takes precedence over any call, and a call is only made when nobody
//! rons. The 4P engine asks the players who can ron first, and offers the calls
//! on the discard only once nobody has ronned.

use std::collections::HashMap;

use riichienv_core::action::{Action, ActionType, Phase};
use riichienv_core::rule::GameRule;
use riichienv_core::state::GameState;
use riichienv_core::state::legal_actions::GameStateLegalActions;
use riichienv_core::types::MeldType;
use serde_json::Value;

/// Noten hands for everyone, P0 to discard.
fn fresh() -> GameState {
    let mut state = GameState::new(0, false, Some(7), 0, GameRule::default_tenhou());
    for (pid, player) in state.players.iter_mut().enumerate() {
        player.hand = [12, 13, 14, 16, 18, 20, 22, 24, 26, 27, 28, 29, 30]
            .iter()
            .map(|t| t * 4 + pid as u8)
            .collect();
        player.melds.clear();
        player.discards.clear();
    }
    state.current_player = 0;
    state.active_players = vec![0];
    state.phase = Phase::WaitAct;
    state.needs_tsumo = false;
    state.is_first_turn = false;
    state.mjai_log.clear();
    state
}

fn offered(state: &GameState, pid: u8, kind: ActionType) -> Option<Action> {
    state
        ._get_legal_actions_internal(pid)
        .into_iter()
        .find(|a| a.action_type == kind)
}

fn step(state: &mut GameState, actions: &[(u8, Action)]) {
    state.step(&actions.iter().cloned().collect::<HashMap<_, _>>());
    assert_eq!(state.last_error, None);
}

fn event_index(state: &GameState, kind: &str) -> Option<usize> {
    state
        .mjai_log
        .iter()
        .position(|line| serde_json::from_str::<Value>(line).unwrap()["type"] == kind)
}

/// P0 discards 1p. P3 waits on 1p/4p with ittsu (23p 55p 123456789s), P2 can
/// pon the 1p.
fn one_pin_discarded() -> GameState {
    let mut state = fresh();
    state.players[2].hand.truncate(11);
    state.players[2].hand.extend([36, 37]);
    state.players[3].hand = vec![40, 44, 53, 54, 72, 76, 80, 84, 88, 92, 96, 100, 104];
    state.players[0].hand.push(39);
    state.drawn_tile = Some(39);
    step(
        &mut state,
        &[(
            0,
            Action::new(ActionType::Discard, Some(39), vec![], Some(0)),
        )],
    );
    state
}

#[test]
fn only_the_ron_is_asked_first() {
    let state = one_pin_discarded();
    assert_eq!(state.phase, Phase::WaitResponse);
    assert_eq!(state.active_players, vec![3]);
    assert!(offered(&state, 3, ActionType::Ron).is_some());
    // The pon is held back until nobody has ronned.
    assert!(offered(&state, 2, ActionType::Pon).is_none());
    assert!(state.pending_call_claims.contains_key(&2));
}

#[test]
fn a_ron_ends_the_hand_without_asking_the_calls() {
    let mut state = one_pin_discarded();
    let ron = offered(&state, 3, ActionType::Ron).unwrap();
    step(&mut state, &[(3, ron)]);
    assert!(state.win_results.contains_key(&3));
    assert!(state.players[2].melds.is_empty());
    assert!(state.pending_call_claims.is_empty());
    assert_eq!(event_index(&state, "pon"), None);
}

#[test]
fn the_calls_are_asked_after_nobody_rons() {
    let mut state = one_pin_discarded();
    let pass = offered(&state, 3, ActionType::Pass).unwrap();
    step(&mut state, &[(3, pass)]);

    // Declining the ron is a missed win; now the pon is asked.
    assert!(state.players[3].missed_agari_doujun);
    assert_eq!(state.phase, Phase::WaitResponse);
    assert_eq!(state.active_players, vec![2]);
    assert!(offered(&state, 3, ActionType::Ron).is_none());
    let pon = offered(&state, 2, ActionType::Pon).unwrap();
    step(&mut state, &[(2, pon)]);

    assert_eq!(state.phase, Phase::WaitAct);
    assert_eq!(state.current_player, 2);
    assert_eq!(state.players[2].melds.len(), 1);
    assert_eq!(state.players[2].melds[0].meld_type, MeldType::Pon);
}

#[test]
fn a_riichi_tile_called_after_the_ron_is_declined_establishes_the_riichi_first() {
    let mut state = fresh();
    // P0: 123m 456m 789m 12p 11s + red 5s. Discarding the red 5s waits on 3p.
    state.players[0].hand = vec![0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 72, 73, 88];
    state.players[0].score = 25000;
    state.drawn_tile = Some(88);
    // P2 holds two 5s to pon it.
    state.players[2].hand.truncate(12);
    state.players[2].hand.push(91);
    // P3: 123456789p 46s 88s waits on 5s with ittsu.
    state.players[3].hand = vec![39, 43, 47, 51, 55, 59, 63, 67, 71, 87, 95, 100, 101];

    step(
        &mut state,
        &[(0, Action::new(ActionType::Riichi, None, vec![], Some(0)))],
    );
    step(
        &mut state,
        &[(
            0,
            Action::new(ActionType::Discard, Some(88), vec![], Some(0)),
        )],
    );
    assert_eq!(state.active_players, vec![3]);
    assert!(offered(&state, 2, ActionType::Pon).is_none());

    let pass = offered(&state, 3, ActionType::Pass).unwrap();
    step(&mut state, &[(3, pass)]);
    // The riichi is not accepted while the calls are still being asked.
    assert_eq!(event_index(&state, "reach_accepted"), None);
    assert_eq!(state.active_players, vec![2]);

    let pon = offered(&state, 2, ActionType::Pon).unwrap();
    step(&mut state, &[(2, pon)]);
    let accepted = event_index(&state, "reach_accepted").unwrap();
    let called = event_index(&state, "pon").unwrap();
    assert!(accepted < called);
    assert_eq!(state.players[0].score, 24000);
    assert_eq!(state.riichi_sticks, 1);
}

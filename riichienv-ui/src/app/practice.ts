import type { BaseViewer } from '../base_viewer';
import { createGameConfig4P, type GameConfig } from '../config';
import { GameState } from '../game_state';
import { TileRenderer } from '../renderers/tile_renderer';
import { RiichiViewer } from '../riichi_viewer';
import type { MjaiEvent, PlayerConfig } from '../types';
import { getWasm } from '../wasm/loader';
import type { Game } from '../wasm/pkg/riichienv_wasm';
import { ACTION_LABELS, buttonActions, discardFor, type LegalAction, randomAction } from './actions';
import { el } from './dom';
import { type SavedGame, saveGame } from './game_store';
import { modeName, SEATS } from './games';
import { type Settlement, settlementRows } from './settlement';

interface SeatObservation {
    legal_actions: LegalAction[];
    new_events: MjaiEvent[];
}

/** What a game is played with, from the game preparation (see SetupScreen). */
export interface GameSettings {
    ruleJson: string;
    ruleName: string;
    /** One of GAME_MODES. */
    mode: string;
    seat: number;
    /** The wall's number; null for a new one each game. */
    seed: number | null;
}

/** The table's settings for a game under `ruleJson`: the rule's starting scores, and no players' names. */
export function tableSettings(ruleJson: string): { config: GameConfig; players: PlayerConfig[] } {
    return {
        config: {
            ...createGameConfig4P(),
            defaultScores: Array(4).fill(JSON.parse(ruleJson).starting_score),
            ruleJson,
        },
        players: [0, 1, 2, 3].map(() => ({ name: '' })),
    };
}

/**
 * The log viewer on `container`, by the one entry the game being played and
 * the saved games both open it with (RiichiViewer): seen from `seat`, with the
 * table's settings of `ruleJson`, frozen for a game being played; in 2D until
 * the viewer's switch between 2D and 3D is used.
 */
export function openViewer(
    container: HTMLElement,
    log: MjaiEvent[],
    { seat, ruleJson, freeze = false }: { seat?: number; ruleJson?: string; freeze?: boolean },
): BaseViewer {
    const table = ruleJson ? tableSettings(ruleJson) : undefined;
    const viewer = RiichiViewer.mount(container, {
        log,
        renderer: '2d',
        perspective: seat,
        freeze,
        config: table?.config,
        players: table?.players,
    }).viewer;
    // A game's table stays put: no zoom on quick taps (a tile is pressed twice to
    // discard it) or two fingers, and no dragging. A log's only zooms no more on
    // quick taps (its playback buttons): the page still scrolls.
    viewer.view.style.touchAction = freeze ? 'none' : 'manipulation';
    return viewer;
}

/** A game's whole log (one MJAI event a line) in the log viewer with its playback, seen from `seat`. */
export function logViewer(container: HTMLElement, log: string[], seat: number, ruleJson: string): BaseViewer {
    return openViewer(
        container,
        log.map((line) => JSON.parse(line)),
        { seat, ruleJson },
    );
}

/** Pause after the random players act, so their moves can be followed. */
const RANDOM_PLAYER_DELAY_MS = 300;

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * The game's result: how it was settled under its rule (see settlementRows),
 * under the rule's name and the game's length; then `buttons`.
 */
function resultPanel(s: Settlement, buttons: HTMLElement[]): HTMLElement {
    const table = el('table');
    const head = el('tr');
    for (const h of ['順位', '席', '持ち点', '素点', '順位点', 'ポイント']) head.append(el('th', h));
    table.append(head);
    for (const r of settlementRows(s)) {
        const row = el('tr');
        if (r.seat === s.human) row.className = 'me';
        for (const text of [r.rank, SEATS[r.seat], r.score, r.base, r.rankPoints, r.points]) row.append(el('td', text));
        table.append(row);
    }
    const bar = el('div');
    bar.className = 'toolbar';
    bar.append(...buttons);
    const panel = el('div');
    panel.className = 'final-result';
    panel.append(el('h2', s.heading), table, bar);
    return panel;
}

/**
 * The practice screen: the user plays one seat against three random players
 * (docs/design.md section 8.3). The game runs in the engine (WASM); the board
 * shows the user's own log, where other players' hands are hidden. At the end
 * of each round all hands are opened to show the result. Every game is saved
 * as it is played (see game_store).
 */
export class PracticeScreen {
    onMenu: (() => void) | null = null;

    /** The screen: it scrolls between the game's result and the viewer below it (the page itself does not move). */
    private root: HTMLElement;
    private viewer: BaseViewer;
    private board: HTMLElement;
    private controls: HTMLElement;
    private prompt: HTMLElement;
    private actions: HTMLElement;
    private result: HTMLElement;
    private settings: GameSettings | null = null;
    /** The game being played as saved, without its log. */
    private saved: SavedGame | null = null;

    private game: Game | null = null;
    /** Increases with every new game, so that an old game's loop stops. */
    private runId = 0;
    private human = 0;
    private config: GameConfig = createGameConfig4P();
    private players: PlayerConfig[] = [];
    /** The board from the user's own log. */
    private seatState: GameState = new GameState([]);
    private legal: LegalAction[] = [];
    private resolveChoice: ((action: LegalAction) => void) | null = null;
    /** Waits for the result of a hand to be closed (see resultClosed). */
    private resultWatch: MutationObserver | null = null;

    constructor(root: HTMLElement) {
        root.replaceChildren();
        this.root = root;

        this.prompt = el('div');
        this.prompt.className = 'prompt';
        this.actions = el('div');
        this.actions.className = 'action-buttons';
        this.controls = el('div');
        this.controls.className = 'practice-controls';
        this.controls.append(this.prompt, this.actions);

        this.board = el('div');
        this.board.id = 'practice-board';
        this.board.onclick = (e) => this.onBoardClick(e);
        this.result = el('div');
        this.result.className = 'final-result-area';
        this.result.hidden = true;

        root.append(this.result, this.board);
        this.viewer = this.gameViewer();
        // Leaving the page keeps the game as far as it has gone.
        window.addEventListener('pagehide', () => this.save());
    }

    /**
     * The table of a game: the log viewer, opened as the saved games open it
     * (openViewer), frozen (no playback panel, round list, change of seat or
     * keys; its switch between 2D and 3D stays); the game moves it on
     * (pushEvent). The action buttons sit on its view, just above the user's
     * hand (--hand-top), in 2D and 3D alike (the viewer clears the container
     * when it is created).
     */
    private gameViewer(): BaseViewer {
        const viewer = openViewer(this.board, [], { freeze: true });
        viewer.view.append(this.controls);
        return viewer;
    }

    /** Start a game with `settings` (the game preparation's). */
    start(settings: GameSettings) {
        this.stop();
        this.settings = settings;
        const seed = settings.seed ?? Math.floor(Math.random() * 2 ** 32);
        const wasm = getWasm()!;
        let game: Game;
        try {
            game = new wasm.Game(settings.mode, BigInt(seed), settings.ruleJson);
        } catch (e) {
            this.setPrompt(`対局を作れませんでした：${e}`);
            return;
        }
        this.setPrompt('');
        this.game?.free();
        this.game = game;
        this.saved = {
            started: new Date().toISOString(),
            ruleName: settings.ruleName,
            rule: settings.ruleJson,
            mode: settings.mode,
            seat: settings.seat,
            seed,
            log: [],
            done: false,
            rank: null,
            points: null,
        };
        this.human = settings.seat;
        ({ config: this.config, players: this.players } = tableSettings(settings.ruleJson));
        this.seatState = new GameState([], this.config, this.players);
        this.viewer.destroy();
        this.viewer = this.gameViewer();
        this.viewer.gameState = this.seatState;
        this.viewer.renderer.viewpoint = this.human;
        this.board.dataset.human = String(this.human);
        this.result.hidden = true;
        // Saved from its start, so that a game left at any time is in the list.
        this.save();
        this.play(game, this.runId).catch((e) => this.setPrompt(`対局を続けられませんでした：${e}`));
    }

    private async play(game: Game, run: number) {
        const human = this.human;
        let shown = 0;
        while (true) {
            const obs: SeatObservation = game.observe(human);
            for (const event of obs.new_events) {
                shown++;
                this.viewer.pushEvent(event);
                if (event.type === 'end_kyoku') {
                    this.save();
                    await this.showRoundResult(game, shown, run);
                    if (run !== this.runId) return;
                }
            }
            if (game.done()) break;

            const actions: Record<number, LegalAction['action']> = {};
            for (let seat = 0; seat < 4; seat++) {
                if (seat === human) continue;
                const legal = (game.observe(seat) as SeatObservation).legal_actions;
                if (legal.length > 0) actions[seat] = randomAction(legal).action;
            }
            if (obs.legal_actions.length > 0) {
                actions[human] = (await this.choose(obs.legal_actions)).action;
                if (run !== this.runId) return;
            } else if (Object.keys(actions).length > 0) {
                await sleep(RANDOM_PLAYER_DELAY_MS);
                if (run !== this.runId) return;
            }
            game.step(JSON.stringify(actions));
            // After each of the user's moves: leaving the page cannot be relied on to save.
            if (human in actions) this.save();
        }
        this.showFinalResult(game);
    }

    /**
     * Wait for the user's action: a hand tile pressed twice to discard it
     * (onBoardClick), or a button. After riichi, with the drawn tile the only
     * discard, it is discarded by itself; when a win or a closed kan can be
     * made instead, 見送り discards it.
     */
    private choose(legal: LegalAction[]): Promise<LegalAction> {
        this.select(null);
        const locked = this.riichiDiscard(legal);
        if (locked && legal.length === 1) return sleep(RANDOM_PLAYER_DELAY_MS).then(() => locked);
        return new Promise((resolve) => {
            this.legal = legal;
            this.actions.replaceChildren();
            const canDiscard = legal.some((a) => a.action.action_type === 'Discard');
            this.board.classList.toggle('awaiting-discard', canDiscard);
            this.resolveChoice = (action) => {
                this.resolveChoice = null;
                this.legal = [];
                this.viewer.renderer.selectedTile = null;
                this.board.classList.remove('awaiting-discard');
                this.actions.replaceChildren();
                this.setPrompt('');
                resolve(action);
            };
            for (const a of buttonActions(legal)) {
                const btn = el('button', ACTION_LABELS[a.action.action_type] ?? a.action.action_type);
                // The buttons that do something stand out from 見送り.
                // A win ends the hand: red, apart from the calls; 見送り stays plain.
                if (['Tsumo', 'Ron'].includes(a.action.action_type)) btn.className = 'act win';
                else if (a.action.action_type !== 'Pass') btn.className = 'act';
                for (const tile of a.mjai.consumed ?? []) {
                    const img = el('span');
                    img.className = 'button-tile';
                    img.append(TileRenderer.getTileElement(tile));
                    btn.append(img);
                }
                btn.onclick = () => this.resolveChoice?.(a);
                this.actions.append(btn);
            }
            if (locked) {
                const pass = el('button', ACTION_LABELS.Pass);
                pass.onclick = () => this.resolveChoice?.(locked);
                this.actions.append(pass);
            }
        });
    }

    /** After riichi: the discard of the drawn tile, when it is the only discard. */
    private riichiDiscard(legal: LegalAction[]): LegalAction | null {
        if (!this.seatState.getState().players[this.human].riichi) return null;
        const discards = legal.filter((a) => a.action.action_type === 'Discard');
        return discards.length === 1 ? discards[0] : null;
    }

    /**
     * A press on a tile of the user's hand: the first picks it out (raised),
     * a second on the same tile discards it; a press on another picks that
     * one out instead.
     */
    private onBoardClick(e: MouseEvent) {
        if (!this.resolveChoice) return;
        const tileEl = (e.target as HTMLElement).closest<HTMLElement>('[data-index]');
        const handEl = tileEl?.closest<HTMLElement>('[data-player]');
        if (!tileEl || handEl?.dataset.player !== String(this.human)) return;
        const hand = this.seatState.getState().players[this.human].hand;
        const index = Number(tileEl.dataset.index);
        const action = discardFor(this.legal, hand[index], index === hand.length - 1);
        if (!action) {
            if (this.legal.some((a) => a.action.action_type === 'Discard')) this.setPrompt('その牌は捨てられません');
        } else if (this.viewer.renderer.selectedTile !== index) {
            this.setPrompt('');
            this.select(index);
        } else {
            this.resolveChoice(action);
        }
    }

    /** Pick out the tile `index` of the user's hand (raised), or none. */
    private select(index: number | null) {
        if ((this.viewer.renderer.selectedTile ?? null) === index) return;
        this.viewer.renderer.selectedTile = index;
        this.viewer.update();
    }

    /** Open all hands at the end of a round, and wait until the result is closed. */
    private async showRoundResult(game: Game, shown: number, run: number) {
        // The whole log and the user's own log have the same events in the same order.
        const events = game
            .mjai_log()
            .slice(0, shown)
            .map((line) => JSON.parse(line));
        const opened = new GameState(events, this.config, this.players);
        opened.jumpTo(opened.events.length);
        this.viewer.gameState = opened;
        this.viewer.update();
        await this.resultClosed();
        if (run !== this.runId || game.done()) return;
        this.viewer.gameState = this.seatState;
        this.viewer.update();
    }

    /**
     * Wait until the result of the hand the viewer shows over the table is
     * closed: it is shown, and then gone (閉じる, or a click beside it).
     */
    private resultClosed(): Promise<void> {
        return new Promise((resolve) => {
            let shown = false;
            this.resultWatch = new MutationObserver(() => {
                if (this.board.querySelector('.re-result-overlay')) {
                    shown = true;
                } else if (shown) {
                    this.resultWatch?.disconnect();
                    this.resultWatch = null;
                    resolve();
                }
            });
            this.resultWatch.observe(this.board, { childList: true, subtree: true });
        });
    }

    /** The game's result (see resultPanel), with what to do next. */
    private showFinalResult(game: Game) {
        const settings = this.settings!;
        const log = el('button', '牌譜');
        log.onclick = () => this.review(game);
        const next = el('button', '次の対局');
        next.onclick = () => this.start(settings);
        const menu = el('button', 'メニュー');
        menu.onclick = () => this.onMenu?.();
        const panel = resultPanel(
            {
                heading: `${settings.ruleName}・${modeName(settings.mode)}`,
                scores: game.scores(),
                ranks: game.ranks(),
                points: game.points(),
                returnScore: JSON.parse(settings.ruleJson).return_score,
                human: this.human,
            },
            [log, next, menu],
        );
        this.result.replaceChildren(panel);
        this.result.hidden = false;
        this.actions.replaceChildren();
        this.root.scrollTo({ top: this.result.offsetTop, behavior: 'smooth' });
    }

    /** The finished game's whole log in the log viewer, below the result. */
    private review(game: Game) {
        this.viewer.destroy();
        this.viewer = logViewer(this.board, game.mjai_log(), this.human, this.settings!.ruleJson);
        this.root.scrollTo({ top: this.board.offsetTop, behavior: 'smooth' });
    }

    /** Save the game being played as far as it has gone. */
    private save() {
        const game = this.game;
        if (!this.saved || !game) return;
        const seat = this.saved.seat;
        const done = game.done();
        saveGame({
            ...this.saved,
            log: game.mjai_log(),
            done,
            rank: done ? game.ranks()[seat] : null,
            points: done ? game.points()[seat] : null,
        }).catch(() => this.setPrompt('対局を保存できませんでした'));
    }

    /** Stop the game being played (leaving the screen, or starting another). */
    stop() {
        this.save();
        this.runId++;
        this.resolveChoice = null;
        this.resultWatch?.disconnect();
        this.resultWatch = null;
        this.actions.replaceChildren();
    }

    private setPrompt(text: string) {
        this.prompt.textContent = text;
    }
}

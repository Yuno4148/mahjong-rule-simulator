import { createGameConfig4P, type GameConfig } from '../config';
import { GameState } from '../game_state';
import { TileRenderer } from '../renderers/tile_renderer';
import type { MjaiEvent, PlayerConfig } from '../types';
import { Viewer } from '../viewer';
import { getWasm } from '../wasm/loader';
import type { Game } from '../wasm/pkg/riichienv_wasm';
import { ACTION_LABELS, buttonActions, discardFor, type LegalAction, randomAction } from './actions';
import { downloadText, el } from './dom';

interface SeatObservation {
    legal_actions: LegalAction[];
    new_events: MjaiEvent[];
}

export const GAME_MODES: [string, string][] = [
    ['4p-half', '半荘戦'],
    ['4p-east', '東風戦'],
    ['4p-single', '1局'],
];

export const SEATS = ['東家', '南家', '西家', '北家'];

/** What a game is played with, from the game preparation (see SetupScreen). */
export interface GameSettings {
    ruleJson: string;
    /** One of GAME_MODES. */
    mode: string;
    seat: number;
    /** The wall's number; null for a new one each game. */
    seed: number | null;
}

/** Pause after the random players act, so their moves can be followed. */
const RANDOM_PLAYER_DELAY_MS = 300;

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * The practice screen: the user plays one seat against three random players
 * (docs/design.md section 8.3). The game runs in the engine (WASM); the board
 * shows the user's own log, where other players' hands are hidden. At the end
 * of each round all hands are opened to show the result.
 */
export class PracticeScreen {
    private viewer: Viewer;
    private board: HTMLElement;
    private prompt: HTMLElement;
    private actions: HTMLElement;
    private result: HTMLElement;
    private settings: GameSettings | null = null;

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

    constructor(root: HTMLElement) {
        root.replaceChildren();

        this.prompt = el('div');
        this.prompt.className = 'prompt';
        this.actions = el('div');
        this.actions.className = 'action-buttons';
        const controls = el('div');
        controls.className = 'practice-controls';
        controls.append(this.prompt, this.actions);

        this.board = el('div');
        this.board.id = 'practice-board';
        this.board.onclick = (e) => this.onBoardClick(e);
        this.result = el('div');
        this.result.className = 'final-result';
        this.result.hidden = true;

        root.append(this.result, this.board);
        // The log viewer's screen, frozen: no playback panel, no round list,
        // no change of seat and no keys; the game moves it on (pushEvent).
        this.viewer = Viewer.fromElement(this.board, [], undefined, undefined, true);
        // The action buttons sit on the table above the user's hand
        // (the viewer clears the container when it is created).
        this.board.append(controls);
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
        this.human = settings.seat;
        const ruleObject = JSON.parse(settings.ruleJson);
        this.config = {
            ...createGameConfig4P(),
            defaultScores: Array(4).fill(ruleObject.starting_score),
            ruleJson: settings.ruleJson,
        };
        this.players = [0, 1, 2, 3].map(() => ({ name: '' }));
        this.seatState = new GameState([], this.config, this.players);
        this.viewer.gameState = this.seatState;
        this.viewer.renderer.viewpoint = this.human;
        this.board.dataset.human = String(this.human);
        this.result.hidden = true;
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
        }
        this.showFinalResult(game);
    }

    /** Wait for the user's action: a click on a hand tile to discard, or a button. */
    private choose(legal: LegalAction[]): Promise<LegalAction> {
        return new Promise((resolve) => {
            this.legal = legal;
            this.actions.replaceChildren();
            const canDiscard = legal.some((a) => a.action.action_type === 'Discard');
            this.board.classList.toggle('awaiting-discard', canDiscard);
            this.resolveChoice = (action) => {
                this.resolveChoice = null;
                this.legal = [];
                this.board.classList.remove('awaiting-discard');
                this.actions.replaceChildren();
                this.setPrompt('');
                resolve(action);
            };
            for (const a of buttonActions(legal)) {
                const btn = el('button', ACTION_LABELS[a.action.action_type] ?? a.action.action_type);
                // Winning and riichi are the main actions.
                if (['Tsumo', 'Ron', 'Riichi'].includes(a.action.action_type)) btn.className = 'primary';
                for (const tile of a.mjai.consumed ?? []) {
                    const img = el('span');
                    img.className = 'button-tile';
                    img.append(TileRenderer.getTileElement(tile));
                    btn.append(img);
                }
                btn.onclick = () => this.resolveChoice?.(a);
                this.actions.append(btn);
            }
        });
    }

    private onBoardClick(e: MouseEvent) {
        if (!this.resolveChoice) return;
        const tileEl = (e.target as HTMLElement).closest<HTMLElement>('[data-index]');
        const handEl = tileEl?.closest<HTMLElement>('[data-player]');
        if (!tileEl || handEl?.dataset.player !== String(this.human)) return;
        const hand = this.seatState.getState().players[this.human].hand;
        const index = Number(tileEl.dataset.index);
        const action = discardFor(this.legal, hand[index], index === hand.length - 1);
        if (action) {
            this.resolveChoice(action);
        } else if (this.legal.some((a) => a.action.action_type === 'Discard')) {
            this.setPrompt('その牌は捨てられません');
        }
    }

    /** Open all hands at the end of a round, and wait until the user goes on. */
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
        await this.waitNext(game.done() ? '対局の結果を見る' : '次の局へ');
        if (run !== this.runId || game.done()) return;
        this.viewer.gameState = this.seatState;
        this.viewer.update();
    }

    private waitNext(label: string): Promise<void> {
        return new Promise((resolve) => {
            const btn = el('button', label);
            this.resolveChoice = null;
            btn.onclick = () => {
                this.actions.replaceChildren();
                resolve();
            };
            this.actions.replaceChildren(btn);
        });
    }

    private showFinalResult(game: Game) {
        const scores = game.scores();
        const ranks = game.ranks();
        const points = game.points();
        const table = el('table');
        const head = el('tr');
        for (const h of ['席', '点数', '順位', 'ポイント']) head.append(el('th', h));
        table.append(head);
        for (let seat = 0; seat < 4; seat++) {
            const row = el('tr');
            if (seat === this.human) row.className = 'me';
            const p = points[seat];
            row.append(
                el('td', SEATS[seat]),
                el('td', scores[seat].toLocaleString()),
                el('td', `${ranks[seat]}位`),
                el('td', `${p > 0 ? '+' : ''}${p.toFixed(1)}`),
            );
            table.append(row);
        }
        const save = el('button', '牌譜を保存（MJAI 形式）');
        const log = game.mjai_log();
        save.onclick = () => {
            const stamp = new Date().toISOString().slice(0, 19).replace(/[-:T]/g, '');
            downloadText(`practice-${stamp}.jsonl`, `${log.join('\n')}\n`, 'application/jsonl');
        };
        const again = el('button', 'もう一度');
        again.onclick = () => this.start(this.settings!);
        const buttons = el('div');
        buttons.className = 'toolbar';
        buttons.append(save, again);
        this.result.replaceChildren(el('h2', '対局の結果'), table, buttons);
        this.result.hidden = false;
        this.actions.replaceChildren();
        this.result.scrollIntoView({ behavior: 'smooth' });
    }

    /** Stop the game being played (leaving the screen, or starting another). */
    stop() {
        this.runId++;
        this.resolveChoice = null;
        this.actions.replaceChildren();
    }

    private setPrompt(text: string) {
        this.prompt.textContent = text;
    }
}

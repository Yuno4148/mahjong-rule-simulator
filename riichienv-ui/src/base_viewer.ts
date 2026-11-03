import { createGameConfig3P, createGameConfig4P, detectPlayerCount, type GameConfig } from './config';
import { closeButton, controlButton } from './control_button';
import { ReplayController } from './controller';
import { GameState } from './game_state';
import {
    ICON_BACK_MOVE,
    ICON_BACK_TURN,
    ICON_FORWARD_MOVE,
    ICON_FORWARD_TURN,
    ICON_NEXT_ROUND,
    ICON_PAUSE,
    ICON_PLAY,
    ICON_PREV_ROUND,
} from './icons';
import type { IRenderer } from './renderers/renderer_interface';
import type { MjaiEvent, PlayerConfig } from './types';
import { initWasm } from './wasm/loader';

/** How the table is drawn: in 2D (Renderer2D) or in 3D (Renderer3D). */
export type RendererKind = '2d' | '3d';

/** Where the viewer keeps the way of drawing last chosen with its switch (in this browser). */
const RENDERER_KEY = 'riichienv-renderer';

function storedRenderer(): RendererKind | null {
    try {
        const kind = localStorage.getItem(RENDERER_KEY);
        return kind === '2d' || kind === '3d' ? kind : null;
    } catch {
        return null;
    }
}

function storeRenderer(kind: RendererKind) {
    try {
        localStorage.setItem(RENDERER_KEY, kind);
    } catch {
        // Kept for this viewer only.
    }
}

export interface BaseViewerInit {
    container: HTMLElement;
    log: MjaiEvent[];
    initialStep?: number;
    perspective?: number;
    freeze?: boolean;
    config?: GameConfig;
    players?: PlayerConfig[];
    /** How the table is drawn until the switch is used (the last choice with it wins). */
    renderer?: RendererKind;
}

/**
 * Abstract base class shared by Viewer (2D) and Viewer3D. The view takes the
 * space it is given (the container's width and the window's height), the
 * playback buttons are one panel in its bottom right corner, beside the hand,
 * and the switch between the table in 2D and in 3D is in its top right corner
 * (also on a frozen viewer, a game being played). Subclasses implement
 * createRenderer() to make the renderer of each kind.
 */
export abstract class BaseViewer {
    gameState: GameState;
    renderer: IRenderer;
    /** How the table is drawn now (see setRenderer). */
    rendererKind: RendererKind;
    container: HTMLElement;
    log: MjaiEvent[];
    controller!: ReplayController;
    isFrozen: boolean = false;
    debugPanel!: HTMLElement;

    protected viewArea!: HTMLElement;
    /** The switch between 2D and 3D, and the controls over the view the table keeps clear of. */
    private rendererSwitch: HTMLElement;
    private controls: HTMLElement[];
    private _rafId: number = 0;
    private _resizeObserver: ResizeObserver | null = null;
    private _windowResizeHandler: (() => void) | null = null;
    private _destroyed = false;

    /** Callback invoked after any navigation action changes position. */
    onPositionChange: (() => void) | null = null;
    /** Callback invoked when viewpoint changes. */
    onViewpointChangeCallback: ((viewpoint: number) => void) | null = null;

    constructor(init: BaseViewerInit) {
        const container = init.container;
        this.isFrozen = init.freeze ?? false;
        this.container = container;
        this.log = init.log;

        initWasm().catch(() => {});

        const gc = this.resolveGameConfig(init);
        this.gameState = new GameState(init.log, gc, init.players);

        // Build DOM skeleton (without renderer-specific parts). Outside the
        // table nothing is painted, as in the practice screen.
        container.innerHTML = '';
        Object.assign(container.style, {
            display: 'block',
            maxWidth: '100%',
            overflow: 'hidden',
            margin: '0',
            padding: '0',
            border: 'none',
            boxSizing: 'border-box',
            userSelect: 'none',
            WebkitUserSelect: 'none',
        });

        // The view: the renderer fits the table to it (keepClearOf).
        const viewArea = document.createElement('div');
        Object.assign(viewArea.style, {
            width: '100%',
            position: 'relative',
            overflow: 'hidden',
            outline: 'none',
        });
        viewArea.tabIndex = 0;
        container.appendChild(viewArea);
        this.viewArea = viewArea;

        // The controls: one panel of playback buttons in the bottom right
        // corner of the view, beside the hand, where the right thumb reaches
        // it (none when frozen), and the switch between 2D and 3D in the top
        // right corner.
        const playback = this.isFrozen ? null : this.playbackPanel();
        if (playback) viewArea.appendChild(playback.holder);
        this.rendererKind = storedRenderer() ?? init.renderer ?? this.defaultRenderer();
        this.rendererSwitch = this.rendererSwitchPanel();
        viewArea.appendChild(this.rendererSwitch);
        this.controls = playback ? [playback.panel, this.rendererSwitch] : [this.rendererSwitch];

        // Debug panel
        this.debugPanel = document.createElement('div');
        this.debugPanel.className = 'debug-panel';
        Object.assign(this.debugPanel.style, {
            position: 'absolute',
            top: '0',
            left: '0',
            width: '100%',
            zIndex: '1000',
        });
        viewArea.appendChild(this.debugPanel);

        // Now create the renderer with the real viewArea
        this.renderer = this.newRenderer(this.rendererKind, gc);
        this.markRendererSwitch();

        if (typeof init.perspective === 'number') {
            this.renderer.viewpoint = init.perspective;
        }

        this.setupControls(playback);
        this.renderer.keepClearOf?.(this.controls);
        this.setupInitialSeek(init.initialStep);
        this.setupResize();
        this.setupRendererCallbacks();

        this.updateImmediate();
    }

    /** Create and return the renderer of `kind`, attached to the given viewArea. */
    protected abstract createRenderer(viewArea: HTMLElement, gc: GameConfig, kind: RendererKind): IRenderer;

    /** How the table is drawn when nothing else says (Viewer3D: in 3D). */
    protected defaultRenderer(): RendererKind {
        return '2d';
    }

    /** The renderer of `kind` on the view; in 2D where 3D cannot be drawn (no WebGL). */
    private newRenderer(kind: RendererKind, gc: GameConfig): IRenderer {
        if (kind === '3d') {
            try {
                return this.createRenderer(this.viewArea, gc, '3d');
            } catch {
                this.rendererKind = '2d';
            }
        }
        return this.createRenderer(this.viewArea, gc, '2d');
    }

    /**
     * Draw the table in `kind` from now on (the switch): the renderer is made
     * anew on the same view, from the same seat, and the choice is kept for
     * the viewers opened later in this browser. What was shown over the table
     * (the result of a hand) is drawn again by the new renderer at once.
     */
    setRenderer(kind: RendererKind) {
        if (this._destroyed || kind === this.rendererKind) return;
        const old = this.renderer;
        old.destroy?.();
        for (const el of this.viewArea.querySelectorAll('.re-modal-overlay')) el.remove();
        this.rendererKind = kind;
        this.renderer = this.newRenderer(kind, this.gameState.config);
        this.renderer.viewpoint = old.viewpoint;
        this.renderer.selectedTile = old.selectedTile;
        this.setupRendererCallbacks();
        this.renderer.keepClearOf?.(this.controls);
        storeRenderer(this.rendererKind);
        this.markRendererSwitch();
        this.updateImmediate();
    }

    /** The switch between the table in 2D and in 3D: a button for each, the one in use pressed. */
    private rendererSwitchPanel(): HTMLElement {
        const panel = document.createElement('div');
        panel.className = 're-renderer-switch';
        panel.setAttribute('role', 'group');
        panel.setAttribute('aria-label', '卓');
        for (const kind of ['2d', '3d'] as const) {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 're-control';
            btn.dataset.renderer = kind;
            btn.textContent = kind.toUpperCase();
            btn.onclick = () => this.setRenderer(kind);
            panel.appendChild(btn);
        }
        return panel;
    }

    private markRendererSwitch() {
        for (const btn of this.rendererSwitch.querySelectorAll<HTMLButtonElement>('button')) {
            btn.setAttribute('aria-pressed', String(btn.dataset.renderer === this.rendererKind));
        }
    }

    private resolveGameConfig(init: BaseViewerInit): GameConfig {
        if (init.config) return init.config;
        const pc = detectPlayerCount(init.log);
        return pc === 3 ? createGameConfig3P() : createGameConfig4P();
    }

    /** The playback buttons in their panel, and the debug panel on the D key (none when frozen). */
    private setupControls(playback: { holder: HTMLElement; panel: HTMLElement } | null) {
        if (!playback) return;
        playback.panel.append(...this.playbackButtons());
        this.viewArea.addEventListener('keydown', (e) => {
            if (e.key === 'd' || e.key === 'D') this.controller.toggleLog(this.debugPanel);
            // Escape closes what is shown over the table, the last first.
            if (e.key === 'Escape') Array.from(this.viewArea.querySelectorAll('.re-modal-overlay')).pop()?.remove();
        });

        this.controller = new ReplayController(this);
        this.controller.setupKeyboardControls(this.viewArea);
        this.controller.setupWheelControls(this.viewArea);

        this.viewArea.addEventListener('mouseenter', () => this.viewArea.focus());
        this.viewArea.addEventListener('click', () => this.viewArea.focus());
    }

    /**
     * The panel of playback buttons (sized by the renderer's --table-scale) in
     * its holder in the bottom right corner of the view, beside the hand.
     */
    private playbackPanel(): { holder: HTMLElement; panel: HTMLElement } {
        const holder = document.createElement('div');
        holder.className = 're-playback-holder';
        const panel = document.createElement('div');
        panel.className = 're-playback';
        panel.setAttribute('role', 'group');
        panel.setAttribute('aria-label', '再生');
        holder.appendChild(panel);
        return { holder, panel };
    }

    /**
     * The playback buttons, in two columns: going back on the left, going
     * forward on the right. Rows from the top: the round, the turn, the move
     * (from the largest step to the smallest, so the round, the farthest jump,
     * is farthest from the thumb), then auto play across both columns. Each
     * shows its symbol over its name; auto play names what pressing it does
     * (自動再生, or 一時停止 while playing).
     */
    private playbackButtons(): HTMLButtonElement[] {
        const auto = controlButton('自動再生', ICON_PLAY, (btn) => this.controller.toggleAutoPlay(btn));
        auto.classList.add('auto');
        auto.dataset.control = 'auto';
        auto.innerHTML =
            `<svg class="when-stopped" viewBox="0 0 24 24" aria-hidden="true">${ICON_PLAY}</svg><span class="when-stopped">自動再生</span>` +
            `<svg class="when-playing" viewBox="0 0 24 24" aria-hidden="true">${ICON_PAUSE}</svg><span class="when-playing">一時停止</span>`;
        // A turn (巡) is the next or previous draw of the player at the bottom.
        return [
            controlButton('前の局', ICON_PREV_ROUND, () => this.controller.prevKyoku()),
            controlButton('次の局', ICON_NEXT_ROUND, () => this.controller.nextKyoku()),
            controlButton('1巡戻る', ICON_BACK_TURN, () => this.controller.prevTurn()),
            controlButton('1巡進む', ICON_FORWARD_TURN, () => this.controller.nextTurn()),
            controlButton('1手戻る', ICON_BACK_MOVE, () => this.controller.stepBackward()),
            controlButton('1手進む', ICON_FORWARD_MOVE, () => this.controller.stepForward()),
            auto,
        ];
    }

    private setupInitialSeek(initialStep?: number) {
        if (typeof initialStep === 'number') {
            this.gameState.jumpTo(initialStep);
            this.updateImmediate();
        }
    }

    /**
     * The view takes the height of the window as it is at each moment (100dvh
     * where the browser has it: a phone's window can be found shorter than it
     * is when a page opens); its width is the container's.
     */
    private setupResize() {
        const dynamic = typeof CSS !== 'undefined' && CSS.supports?.('height', '100dvh');
        const doResize = () => {
            this.viewArea.style.height = dynamic ? '100dvh' : `${window.innerHeight}px`;
        };
        doResize();
        this._resizeObserver = new ResizeObserver(doResize);
        this._resizeObserver.observe(this.container);
        this._windowResizeHandler = doResize;
        window.addEventListener('resize', this._windowResizeHandler);
    }

    private setupRendererCallbacks() {
        if (!this.isFrozen) {
            this.renderer.onViewpointChange = (pIdx: number) => {
                if (this.renderer.viewpoint !== pIdx) {
                    this.renderer.viewpoint = pIdx;
                    this.update();
                    this.onViewpointChangeCallback?.(pIdx);
                }
            };
            this.renderer.onCenterClick = () => {
                this.showRoundSelector();
            };
        }
    }

    /** Add an event that has just happened (a game being played) and show the table after it. */
    pushEvent(event: MjaiEvent) {
        this.gameState.appendEvent(event);
        this.update();
    }

    showRoundSelector() {
        const pc = this.gameState.config.playerCount;

        const overlay = document.createElement('div');
        overlay.className = 're-modal-overlay';
        overlay.onclick = () => overlay.remove();

        const content = document.createElement('div');
        content.className = 're-modal-content';
        content.onclick = (e) => e.stopPropagation();

        const title = document.createElement('h3');
        title.textContent = '局の一覧';
        title.className = 're-modal-title';
        title.style.marginTop = '0';
        content.appendChild(title);

        const table = document.createElement('table');
        table.className = 're-kyoku-table';

        const thead = document.createElement('thead');
        const headerRow = document.createElement('tr');
        const state = this.gameState.getState();
        for (const label of ['局', '本場']) {
            const th = document.createElement('th');
            th.textContent = label;
            headerRow.appendChild(th);
        }
        for (let i = 0; i < pc; i++) {
            const th = document.createElement('th');
            th.textContent = state.playerNames?.[i] || `${i}`;
            headerRow.appendChild(th);
        }
        thead.appendChild(headerRow);
        table.appendChild(thead);

        const tbody = document.createElement('tbody');
        const kyokus = this.gameState.kyokus;

        kyokus.forEach((k, idx) => {
            const tr = document.createElement('tr');
            tr.onclick = () => {
                this.gameState.jumpToKyoku(idx);
                this.update();
                overlay.remove();
            };

            const winds = this.gameState.config.winds;
            const w = winds[Math.floor(k.round / pc)] || winds[0];
            const rNum = (k.round % pc) + 1;
            const roundStr = `${w}${rNum}局`;

            let scoresCells = '';
            for (let i = 0; i < pc; i++) {
                scoresCells += `<td>${k.scores[i] ?? '-'}</td>`;
            }

            tr.innerHTML = `
                <td>${roundStr}</td>
                <td>${k.honba}</td>
                ${scoresCells}
            `;
            tbody.appendChild(tr);
        });
        table.appendChild(tbody);
        content.appendChild(table);

        const footer = document.createElement('div');
        footer.className = 're-modal-footer';
        footer.appendChild(closeButton(overlay));
        content.appendChild(footer);

        overlay.appendChild(content);
        (this.viewArea || this.container).appendChild(overlay);
    }

    update() {
        if (this._destroyed || !this.gameState || !this.renderer) return;
        if (this._rafId) cancelAnimationFrame(this._rafId);
        this._rafId = requestAnimationFrame(() => {
            this._rafId = 0;
            this.updateImmediate();
        });
    }

    updateImmediate() {
        if (this._destroyed || !this.gameState || !this.renderer) return;
        const state = this.gameState.getState();
        this.renderer.render(state, this.debugPanel);
    }

    destroy() {
        this._destroyed = true;
        if (this.controller) {
            this.controller.stopAutoPlay();
        }
        if (this._rafId) {
            cancelAnimationFrame(this._rafId);
            this._rafId = 0;
        }
        if (this._resizeObserver) {
            this._resizeObserver.disconnect();
            this._resizeObserver = null;
        }
        if (this._windowResizeHandler) {
            window.removeEventListener('resize', this._windowResizeHandler);
            this._windowResizeHandler = null;
        }
        this.renderer.destroy?.();
        this.container.innerHTML = '';
    }
}

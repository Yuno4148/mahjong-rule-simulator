import { createGameConfig3P, createGameConfig4P, detectPlayerCount, type GameConfig } from './config';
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

export interface BaseViewerInit {
    container: HTMLElement;
    log: MjaiEvent[];
    initialStep?: number;
    perspective?: number;
    freeze?: boolean;
    config?: GameConfig;
    players?: PlayerConfig[];
}

/**
 * Abstract base class shared by Viewer (2D) and Viewer3D.
 * Subclasses implement getLayoutInfo() and createRenderer() to configure the specific renderer.
 */
export abstract class BaseViewer {
    gameState: GameState;
    renderer: IRenderer;
    container: HTMLElement;
    log: MjaiEvent[];
    controller!: ReplayController;
    isFrozen: boolean = false;
    debugPanel!: HTMLElement;

    protected viewArea!: HTMLElement;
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

        const scrollContainer = document.createElement('div');
        Object.assign(scrollContainer.style, {
            width: '100%',
            overflow: 'hidden',
            display: 'flex',
            justifyContent: 'center',
            alignItems: 'flex-start',
        });
        container.appendChild(scrollContainer);

        const scaleWrapper = document.createElement('div');
        Object.assign(scaleWrapper.style, {
            position: 'relative',
            overflow: 'hidden',
        });
        scrollContainer.appendChild(scaleWrapper);

        // Get layout info from subclass first (dimensions only, viewArea not yet created)
        const layoutInfo = this.getLayoutInfo(gc, init.log);
        const fluid = layoutInfo.fluid ?? false;
        if (fluid) scaleWrapper.style.width = '100%';

        const contentWrapper = document.createElement('div');
        Object.assign(contentWrapper.style, {
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            position: 'absolute',
            top: '0',
            left: '0',
            width: `${layoutInfo.contentWidth}px`,
            height: `${layoutInfo.contentHeight}px`,
            flexShrink: '0',
            transformOrigin: 'top left',
        });
        if (fluid) {
            Object.assign(contentWrapper.style, { position: 'relative', width: '100%', height: 'auto' });
        }
        scaleWrapper.appendChild(contentWrapper);

        // Create view area
        const viewArea = document.createElement('div');
        Object.assign(viewArea.style, {
            width: `${layoutInfo.viewAreaWidth}px`,
            height: `${layoutInfo.viewAreaHeight}px`,
            position: 'relative',
            flexShrink: '0',
            outline: 'none',
        });
        if (fluid) Object.assign(viewArea.style, { width: '100%', overflow: 'hidden' });
        viewArea.tabIndex = 0;
        contentWrapper.appendChild(viewArea);
        this.viewArea = viewArea;

        // Create the controls: a row below the table, or with `controlsOnView`
        // one panel of playback buttons in the bottom right corner of the view,
        // beside the hand, where the right thumb reaches it (none when frozen).
        const onView = layoutInfo.controlsOnView ?? false;
        const playback = onView && !this.isFrozen ? this.playbackPanel() : null;
        if (playback) viewArea.appendChild(playback.holder);
        const controls = document.createElement('div');
        Object.assign(controls.style, {
            display: 'flex',
            flexWrap: 'wrap',
            gap: '8px',
            justifyContent: 'center',
            zIndex: '500',
        });
        if (!onView) contentWrapper.appendChild(controls);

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
        this.renderer = this.createRenderer(viewArea, gc, init.log);

        if (typeof init.perspective === 'number') {
            this.renderer.viewpoint = init.perspective;
        }

        this.setupControls(controls, playback);
        this.renderer.keepClearOf?.(playback ? [playback.panel] : []);
        this.setupInitialSeek(init.initialStep);
        if (fluid) this.setupFluidResize(onView ? null : controls);
        else this.setupResize(layoutInfo.contentWidth, layoutInfo.contentHeight, scaleWrapper, contentWrapper);
        this.setupRendererCallbacks();

        this.updateImmediate();
    }

    /**
     * Return layout dimensions. Called before viewArea is created. With
     * `fluid`, the view has no fixed size: it takes the container's width and
     * the window's height less the controls, and the dimensions are unused.
     * With `controlsOnView`, the controls are one panel of playback buttons at
     * the bottom right of the view instead of a row below it.
     */
    protected abstract getLayoutInfo(
        gc: GameConfig,
        log: MjaiEvent[],
    ): {
        contentWidth: number;
        contentHeight: number;
        viewAreaWidth: number;
        viewAreaHeight: number;
        fluid?: boolean;
        controlsOnView?: boolean;
    };

    /** Create and return the renderer, attached to the given viewArea. */
    protected abstract createRenderer(viewArea: HTMLElement, gc: GameConfig, log: MjaiEvent[]): IRenderer;

    private resolveGameConfig(init: BaseViewerInit): GameConfig {
        if (init.config) return init.config;
        const pc = detectPlayerCount(init.log);
        return pc === 3 ? createGameConfig3P() : createGameConfig4P();
    }

    /**
     * Put the buttons in the row of controls, or the playback buttons in the
     * panel when given (the debug panel then opens with the D key).
     */
    private setupControls(controls: HTMLElement, playback: { holder: HTMLElement; panel: HTMLElement } | null) {
        if (!this.isFrozen) {
            if (playback) {
                playback.panel.append(...this.playbackButtons());
                this.viewArea.addEventListener('keydown', (e) => {
                    if (e.key === 'd' || e.key === 'D') this.controller.toggleLog(null, this.debugPanel);
                });
            } else {
                const button = (label: string, onClick: (btn: HTMLButtonElement) => void): HTMLButtonElement => {
                    const btn = document.createElement('button');
                    btn.type = 'button';
                    btn.className = 're-btn';
                    btn.textContent = label;
                    btn.onclick = () => onClick(btn);
                    return btn;
                };
                // A turn (巡) is the next or previous draw of the player at the bottom.
                const back = [
                    button('前の局', () => this.controller.prevKyoku()),
                    button('1巡戻る', () => this.controller.prevTurn()),
                    button('1手戻る', () => this.controller.stepBackward()),
                ];
                const forward = [
                    button('1手進む', () => this.controller.stepForward()),
                    button('1巡進む', () => this.controller.nextTurn()),
                    button('次の局', () => this.controller.nextKyoku()),
                ];
                const auto = button('自動再生', (btn) => this.controller.toggleAutoPlay(btn));
                auto.dataset.control = 'auto';
                const debug = button('デバッグ', (btn) => this.controller.toggleLog(btn, this.debugPanel));
                controls.append(...back, ...forward, auto, debug);
            }

            this.controller = new ReplayController(this);
            this.controller.setupKeyboardControls(this.viewArea);
            this.controller.setupWheelControls(this.viewArea);

            this.viewArea.addEventListener('mouseenter', () => this.viewArea.focus());
            this.viewArea.addEventListener('click', () => this.viewArea.focus());
        } else {
            controls.style.display = 'none';
        }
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
     * shows its symbol over its name (the names of the 2D row); auto play
     * names what pressing it does (自動再生, or 一時停止 while playing).
     */
    private playbackButtons(): HTMLButtonElement[] {
        const button = (name: string, icon: string, onClick: (btn: HTMLButtonElement) => void): HTMLButtonElement => {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${icon}</svg><span>${name}</span>`;
            btn.onclick = () => onClick(btn);
            return btn;
        };
        const auto = button('自動再生', ICON_PLAY, (btn) => this.controller.toggleAutoPlay(btn));
        auto.className = 'auto';
        auto.dataset.control = 'auto';
        auto.innerHTML =
            `<svg class="when-stopped" viewBox="0 0 24 24" aria-hidden="true">${ICON_PLAY}</svg><span class="when-stopped">自動再生</span>` +
            `<svg class="when-playing" viewBox="0 0 24 24" aria-hidden="true">${ICON_PAUSE}</svg><span class="when-playing">一時停止</span>`;
        // A turn (巡) is the next or previous draw of the player at the bottom.
        return [
            button('前の局', ICON_PREV_ROUND, () => this.controller.prevKyoku()),
            button('次の局', ICON_NEXT_ROUND, () => this.controller.nextKyoku()),
            button('1巡戻る', ICON_BACK_TURN, () => this.controller.prevTurn()),
            button('1巡進む', ICON_FORWARD_TURN, () => this.controller.nextTurn()),
            button('1手戻る', ICON_BACK_MOVE, () => this.controller.stepBackward()),
            button('1手進む', ICON_FORWARD_MOVE, () => this.controller.stepForward()),
            auto,
        ];
    }

    private setupInitialSeek(initialStep?: number) {
        if (typeof initialStep === 'number') {
            this.gameState.jumpTo(initialStep);
            this.updateImmediate();
        }
    }

    private setupResize(baseW: number, baseH: number, scaleWrapper: HTMLElement, contentWrapper: HTMLElement) {
        const doResize = (availableW: number) => {
            const availableH = window.innerHeight;
            if (availableW === 0) return;
            const scale = Math.min(availableW / baseW, availableH / baseH, 1.0);
            contentWrapper.style.transform = `scale(${scale})`;
            scaleWrapper.style.width = `${Math.floor(baseW * scale)}px`;
            scaleWrapper.style.height = `${Math.floor(baseH * scale)}px`;
        };

        this._resizeObserver = new ResizeObserver((entries) => {
            for (const entry of entries) {
                doResize(entry.contentRect.width);
            }
        });
        this._resizeObserver.observe(this.container);

        this._windowResizeHandler = () => doResize(this.container.clientWidth);
        window.addEventListener('resize', this._windowResizeHandler);
    }

    /** The view takes the height of the window less the row of controls, if any; its width is the container's. */
    private setupFluidResize(controls: HTMLElement | null) {
        const doResize = () => {
            this.viewArea.style.height = `${Math.max(0, window.innerHeight - (controls?.offsetHeight ?? 0))}px`;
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

    showRoundSelector() {
        const pc = this.gameState.config.playerCount;

        const overlay = document.createElement('div');
        overlay.className = 're-modal-overlay';
        overlay.onclick = () => overlay.remove();

        const content = document.createElement('div');
        content.className = 're-modal-content';
        content.onclick = (e) => e.stopPropagation();

        const title = document.createElement('h3');
        title.textContent = 'Jump to Round';
        title.className = 're-modal-title';
        title.style.marginTop = '0';
        content.appendChild(title);

        const table = document.createElement('table');
        table.className = 're-kyoku-table';

        const thead = document.createElement('thead');
        const headerRow = document.createElement('tr');
        const state = this.gameState.getState();
        for (const label of ['Round', 'Honba']) {
            const th = document.createElement('th');
            th.textContent = label;
            headerRow.appendChild(th);
        }
        for (let i = 0; i < pc; i++) {
            const th = document.createElement('th');
            th.textContent = state.playerNames?.[i] || `P${i}`;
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
            const roundStr = `${w}${rNum}`;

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
        this.container.innerHTML = '';
    }
}

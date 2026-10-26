import { createLayoutConfig4P, type LayoutConfig } from '../config';
import { CALL_LABELS, FONT_URL } from '../constants';
import { VIEWER_CSS } from '../styles';
import type { BoardState } from '../types';
import { CenterRenderer } from './center_renderer';
import { HandRenderer } from './hand_renderer';
import type { IRenderer } from './renderer_interface';
import { ResultRenderer } from './result_renderer';
import { RiverRenderer } from './river_renderer';
import { TileRenderer } from './tile_renderer';

/** A rectangle of the view, in its -1..1 units (y up). */
export interface ViewRect {
    left: number;
    right: number;
    top: number;
    bottom: number;
}
/** The controls over the view (see clearRects): their rectangles, and the width they take from either side. */
export interface ClearRects {
    rects: ViewRect[];
    inset: number;
}
/**
 * The parts over the view (the controls) take the drawing's scale, and the
 * drawing keeps clear of them: the two are fitted together for at most this
 * many rounds until the scale changes by less than SCALE_SETTLED.
 */
const SCALE_ROUNDS = 4;
const SCALE_SETTLED = 0.01;

export class Renderer2D implements IRenderer {
    container: HTMLElement;
    protected boardElement: HTMLElement | null = null;
    private layout: LayoutConfig;
    viewpoint: number = 0;

    // Persistent DOM slots to avoid full destruction/rebuild
    private centerSlot: HTMLElement | null = null;
    private playerWrappers: HTMLElement[] = [];
    private playerDivs: HTMLElement[] = [];
    private hadModal: boolean = false;
    /** The step (event index) of the result of a hand shown last. */
    private resultStep = -1;
    /** The step whose result of a hand was closed: it stays closed while the view stays on that step. */
    private closedStep = -1;
    /**
     * Elements over the view (the controls) that the drawing keeps clear of.
     * Null until they are given: the board then keeps its size, in a view of
     * its own size (the practice screen).
     */
    protected clearOf: HTMLElement[] | null = null;
    /** What the view was last fitted for (see fitView); emptied to fit it again. */
    protected fittedKey = '';
    protected lastState: BoardState | null = null;

    constructor(container: HTMLElement, layout?: LayoutConfig) {
        this.container = container;
        this.layout = layout ?? createLayoutConfig4P();

        let style = document.getElementById('riichienv-viewer-style') as HTMLStyleElement;
        if (!style) {
            style = document.createElement('style');
            style.id = 'riichienv-viewer-style';
            style.textContent = `
                ${VIEWER_CSS}
            `;
            document.head.appendChild(style);
            const font = document.createElement('link');
            font.rel = 'stylesheet';
            font.href = FONT_URL;
            document.head.appendChild(font);
        }
    }

    onViewpointChange: ((pIdx: number) => void) | null = null;
    onCenterClick: (() => void) | null = null;

    /**
     * From now on fit the drawing to the view, clear of `elements` (the
     * controls over it); the view takes the space it is given, so draw again
     * when its size changes.
     */
    keepClearOf(elements: HTMLElement[]) {
        if (this.clearOf === null) {
            new ResizeObserver(() => {
                if (this.lastState) this.render(this.lastState);
            }).observe(this.container);
        }
        this.clearOf = elements;
        this.fittedKey = '';
    }

    /**
     * Fit the board to the view (once keepClearOf has been called): as large
     * as the view allows, centred, with the margin of the 2D view around it
     * (viewAreaSize against boardSize), and the width of the controls kept
     * free on both sides so that they never cover it. Renderer3D fits its
     * table instead.
     */
    protected fitView() {
        const board = this.boardElement;
        const width = this.container.clientWidth;
        const height = this.container.clientHeight;
        if (!board || this.clearOf === null || !width || !height) return;
        const key = JSON.stringify([width, height]);
        if (this.fittedKey === key) return;
        const scale = this.settleScale(
            width,
            height,
            ({ inset }) => Math.min(height, width - 2 * inset) / this.layout.viewAreaSize,
        );
        board.style.transform = `translate(-50%, -50%) scale(${scale})`;
        this.fittedKey = key;
    }

    /**
     * The scale of the drawing on the screen, which the parts over the view
     * take too (--table-scale on the view): `scaleFor` gives it for the room
     * the controls leave, and as the controls change with it, the two are
     * fitted together until the scale settles.
     */
    protected settleScale(width: number, height: number, scaleFor: (clear: ClearRects) => number): number {
        let scale = Number.parseFloat(this.container.style.getPropertyValue('--table-scale')) || 1;
        for (let round = 0; round < SCALE_ROUNDS; round++) {
            this.container.style.setProperty('--table-scale', String(scale));
            const next = scaleFor(this.clearRects(width, height));
            const settled = Math.abs(next - scale) < SCALE_SETTLED * scale;
            scale = next;
            if (settled) break;
        }
        this.container.style.setProperty('--table-scale', String(scale));
        return scale;
    }

    /** The controls over the view, in its -1..1 units and in px from its left and right sides. */
    private clearRects(width: number, height: number): ClearRects {
        const box = this.container.getBoundingClientRect();
        const scale = box.width / width || 1;
        let inset = 0;
        const rects = (this.clearOf ?? []).map((el) => {
            const r = el.getBoundingClientRect();
            const x0 = (r.left - box.left) / scale;
            const x1 = (r.right - box.left) / scale;
            const y0 = (r.top - box.top) / scale;
            const y1 = (r.bottom - box.top) / scale;
            inset = Math.max(inset, x0 + x1 < width ? x1 : width - x0);
            return {
                left: (2 * x0) / width - 1,
                right: (2 * x1) / width - 1,
                top: 1 - (2 * y0) / height,
                bottom: 1 - (2 * y1) / height,
            };
        });
        return { rects, inset };
    }

    /** Ensure persistent board structure exists. Creates slots on first call. Rebuilds if player count changes. */
    private ensureBoardStructure(pc: number): void {
        if (this.boardElement && this.centerSlot && this.playerWrappers.length === pc) return;

        // Player count changed — tear down existing slots before rebuilding
        if (this.boardElement && this.playerWrappers.length > 0 && this.playerWrappers.length !== pc) {
            if (this.centerSlot) {
                this.centerSlot.remove();
                this.centerSlot = null;
            }
            this.playerWrappers.forEach((w) => w.remove());
            this.playerWrappers = [];
            this.playerDivs = [];
        }

        if (!this.boardElement) {
            this.boardElement = document.createElement('div');
            this.boardElement.className = 'mahjong-board';
            Object.assign(this.boardElement.style, {
                width: `${this.layout.boardSize}px`,
                height: `${this.layout.boardSize}px`,
                position: 'absolute',
                top: '50%',
                left: '50%',
                transform: 'translate(-50%, -50%)',
                transformOrigin: 'center center',
            });
            this.container.appendChild(this.boardElement);
        }

        // Create center slot
        this.centerSlot = document.createElement('div');
        this.centerSlot.className = 'center-slot';
        this.boardElement.appendChild(this.centerSlot);

        // Create player wrapper slots
        this.playerWrappers = [];
        this.playerDivs = [];
        for (let i = 0; i < pc; i++) {
            const wrapper = document.createElement('div');
            Object.assign(wrapper.style, {
                position: 'absolute',
                top: '50%',
                left: '50%',
                width: '0',
                height: '0',
                display: 'flex',
                justifyContent: 'center',
            });

            const pDiv = document.createElement('div');
            Object.assign(pDiv.style, {
                width: '600px',
                height: '250px',
                display: 'block',
                transform: 'translateY(120px)',
                position: 'relative',
                padding: '10px',
                contain: 'layout style',
            });

            wrapper.appendChild(pDiv);
            this.boardElement.appendChild(wrapper);
            this.playerWrappers.push(wrapper);
            this.playerDivs.push(pDiv);
        }
    }

    render(state: BoardState, debugPanel?: HTMLElement) {
        this.lastState = state;
        const pc = state.playerCount;

        // Ensure persistent DOM structure exists
        this.ensureBoardStructure(pc);
        const board = this.boardElement!;

        // Suppress style recalculation during DOM batch updates.
        // content-visibility: hidden tells the browser to skip layout/paint/style
        // for all descendants while we mutate the DOM. On restore, only a single
        // style recalc pass is performed instead of incremental per-mutation recalcs.
        if ('contentVisibility' in board.style) {
            (board.style as any).contentVisibility = 'hidden';
        }

        // Clear modals only if we had one previously. A result of a hand that
        // is no longer there was closed (閉じる, Escape or a click beside it).
        if (this.hadModal) {
            if (!this.container.querySelector('.re-result-overlay')) this.closedStep = this.resultStep;
            const oldModals = this.container.querySelectorAll('.re-modal-overlay');
            oldModals.forEach((el) => el.remove());
            this.hadModal = false;
        }
        if (state.eventIndex !== this.closedStep) this.closedStep = -1;

        // Update center slot content
        const center = CenterRenderer.renderCenter(state, this.onCenterClick, this.viewpoint);
        this.centerSlot!.replaceChildren(center);

        const angles = this.layout.playerAngles;

        // Collect waits and build per-player "danger waits" (exclude own waits from own hand highlight)
        const activeWaits = new Set<string>();
        const ownWaitsByPlayer = state.players.map(() => new Set<string>());
        const normalize = (t: string) => t.replace('0', '5').replace('r', '');
        state.players.forEach((pl, idx) => {
            if (pl.waits && pl.waits.length > 0) {
                pl.waits.forEach((w) => {
                    const normW = normalize(w);
                    activeWaits.add(normW);
                    ownWaitsByPlayer[idx].add(normW);
                });
            }
        });
        const dangerWaitsByPlayer = ownWaitsByPlayer.map((_, idx) => {
            const dangerWaits = new Set<string>();
            ownWaitsByPlayer.forEach((waits, otherIdx) => {
                if (otherIdx !== idx) {
                    waits.forEach((w) => dangerWaits.add(w));
                }
            });
            return dangerWaits;
        });

        state.players.forEach((p, i) => {
            const relIndex = (i - this.viewpoint + pc) % pc;

            // Update wrapper transform (may change with viewpoint). The parts of
            // the seat inherit its angle as --seat-angle (read by Renderer3D).
            this.playerWrappers[i].style.setProperty('--seat-angle', `${angles[relIndex]}deg`);
            this.playerWrappers[i].style.transform = 'rotate(var(--seat-angle))';

            // Build new content for the player div
            const children: HTMLElement[] = [];

            // Call Overlay Logic
            let showOverlay = false;
            let label = '';

            // Standard Checks (Actor-based)
            if (state.lastEvent && state.lastEvent.actor === i) {
                const type = state.lastEvent.type;
                if (CALL_LABELS[type]) {
                    label = CALL_LABELS[type];
                    showOverlay = true;
                } else if (type === 'hora') {
                    label = state.lastEvent.target === state.lastEvent.actor ? 'ツモ' : 'ロン';
                    showOverlay = true;
                }
            }

            // Ryukyoku Check (For Viewpoint Player Only)
            if (state.lastEvent && state.lastEvent.type === 'ryukyoku' && i === this.viewpoint) {
                label = '流局';
                showOverlay = true;
            }

            if (showOverlay && label) {
                const overlay = document.createElement('div');
                overlay.className = 'call-overlay';
                overlay.textContent = label;
                children.push(overlay);
            }

            // Wait Indicator Logic
            if (p.waits && p.waits.length > 0) {
                const wDiv = document.createElement('div');
                wDiv.className = 'wait-indicator';
                Object.assign(wDiv.style, {
                    position: 'absolute',
                    top: '130px',
                    left: '50%',
                    transform: 'translateX(140px)',
                    background: 'rgba(0,0,0,0.8)',
                    color: '#fff',
                    padding: '5px 10px',
                    borderRadius: '4px',
                    fontSize: '14px',
                    zIndex: '50',
                    display: 'flex',
                    gap: '4px',
                    alignItems: 'center',
                    pointerEvents: 'none',
                });
                const waitLabel = document.createElement('span');
                waitLabel.style.marginRight = '4px';
                waitLabel.textContent = '待ち';
                wDiv.appendChild(waitLabel);
                p.waits.forEach((w: string) => {
                    const d = document.createElement('div');
                    d.style.width = '24px';
                    d.style.height = '34px';
                    d.appendChild(TileRenderer.getTileElement(w));
                    wDiv.appendChild(d);
                });
                children.push(wDiv);
            }

            // River
            const riverRow = document.createElement('div');
            Object.assign(riverRow.style, {
                display: 'flex',
                alignItems: 'flex-start',
                justifyContent: 'center',
                position: 'absolute',
                top: '10px',
                left: '50%',
                transform: 'translateX(-50%)',
                zIndex: '5',
            });

            let riverDAnim;
            if (state.dahaiAnim && state.currentActor === i) {
                riverDAnim = state.dahaiAnim;
            }
            const riverDiv = RiverRenderer.renderRiver(p.discards, activeWaits, riverDAnim);
            riverRow.appendChild(riverDiv);
            children.push(riverRow);

            // Hand
            let hasDraw = false;
            let shouldAnimate = false;

            if (state.currentActor === i && state.lastEvent) {
                const type = state.lastEvent.type;
                if (type === 'tsumo' && state.lastEvent.actor === i) {
                    hasDraw = true;
                    shouldAnimate = true;
                } else if (type === 'reach' && state.lastEvent.actor === i) {
                    hasDraw = true;
                    shouldAnimate = false;
                }
            }

            const playerState = state.players[i];
            let dAnim;
            if (state.dahaiAnim && state.currentActor === i) {
                dAnim = state.dahaiAnim;
            }

            const hand = HandRenderer.renderHand(
                playerState.hand,
                playerState.melds,
                i,
                dangerWaitsByPlayer[i],
                hasDraw,
                dAnim,
                shouldAnimate,
                pc,
            );
            children.push(hand);

            // Replace player div content via DocumentFragment (single reflow)
            const frag = document.createDocumentFragment();
            for (const child of children) frag.appendChild(child);
            this.playerDivs[i].replaceChildren(frag);
        });

        // Restore rendering — triggers a single style recalc for the entire board
        if ('contentVisibility' in board.style) {
            (board.style as any).contentVisibility = '';
        }

        // End Kyoku Modal (not again on a step where it was closed)
        if (
            state.lastEvent &&
            state.lastEvent.type === 'end_kyoku' &&
            state.lastEvent.meta &&
            state.eventIndex !== this.closedStep
        ) {
            let modal: HTMLElement | null = null;

            if (state.lastEvent.meta.ryukyoku) {
                modal = ResultRenderer.renderRyukyokuModal(state.lastEvent.meta.ryukyoku, state, this.viewpoint);
            } else if (state.lastEvent.meta.results) {
                const results = state.lastEvent.meta.results;
                modal = ResultRenderer.renderModal(results, state, this.viewpoint);
            }

            if (modal) {
                modal.onclick = (e) => {
                    if (e.target === modal) {
                        modal!.remove();
                    }
                };
                this.container.appendChild(modal);
                this.hadModal = true;
                this.resultStep = state.eventIndex;
            }
        }

        if (debugPanel) {
            const lastEvStr = state.lastEvent ? JSON.stringify(state.lastEvent, null, 2) : 'null';
            const text = `Event: ${state.eventIndex} / ${state.totalEvents}\nLast Event:\n${lastEvStr}`;
            if (debugPanel.textContent !== text) {
                debugPanel.textContent = text;
            }
        }

        this.fitView();
    }
}

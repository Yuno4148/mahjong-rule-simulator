import { createLayoutConfig4P, type LayoutConfig } from '../config';
import { CALL_LABELS, COLORS, FONT_URL, SELECTED_RISE } from '../constants';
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
/**
 * The controls over the view (see clearRects): their rectangles, the width
 * they take from either side, and the height those in the top half take from
 * the top and those in the bottom half from the bottom (px).
 */
export interface ClearRects {
    rects: ViewRect[];
    inset: number;
    top: number;
    bottom: number;
}
/**
 * Where the table and the bottom seat's hand below it (the unit) may go, clear
 * of the controls (see unitRoom): its width, and its top and bottom in px from
 * the top of the view.
 */
export interface UnitRoom {
    width: number;
    top: number;
    bottom: number;
}
/** The unit on the view: its top (the table's) and its bottom (under the hand), in px from the top of the view. */
export interface Unit {
    top: number;
    bottom: number;
}
/**
 * The parts over the view (the controls) take the drawing's scale, and the
 * drawing keeps clear of them: the two are fitted together for at most this
 * many rounds until the scale changes by less than SCALE_SETTLED.
 */
const SCALE_ROUNDS = 4;
const SCALE_SETTLED = 0.01;

/**
 * Hand of the bottom seat (the viewpoint), in 2D and in 3D alike: drawn apart
 * from the table, just under its near edge (the two make one unit), as wide
 * as the view allows but its tiles at most HAND_MAX_SHARE of its height (as
 * tall as the tiles of the reference's hand, Mahjong Soul), standing on the
 * bottom of the unit with no margin below them, as the reference's do.
 * HAND_MARGIN, at its sides, is in the units of the 2D board and takes the
 * hand's scale.
 */
export const HAND_MARGIN = 8;
export const HAND_MAX_SHARE = 0.13;
/** The bottom seat's hand row on the board (closed tiles, drawn tile and melds), in board px from its centre. */
export interface HandRow {
    left: number;
    right: number;
    bottom: number;
    height: number;
}
/** The bottom seat's hand on the screen: its scale, its row's bottom on the board, and the height and margin it takes. */
export interface HandFit {
    s: number;
    bottom: number;
    /** Height it takes on the screen, with its margin. */
    height: number;
    margin: number;
}

export class Renderer2D implements IRenderer {
    container: HTMLElement;
    protected boardElement: HTMLElement | null = null;
    private layout: LayoutConfig;
    viewpoint: number = 0;
    /** Draws the board again when the view's size changes (see keepClearOf). */
    private resizeObserver: ResizeObserver | null = null;
    /** The layer over the view that holds the bottom seat's hand, apart from the board (see placeHand). */
    private handLayer: HTMLElement | null = null;
    /** The felt under the board, reaching down under the bottom seat's hand (see placeFelt). */
    private felt: HTMLElement | null = null;
    /** The bottom seat's hand on the screen, as the view was last fitted (see fitHand). */
    protected handFit: HandFit | null = null;
    /** The table and the hand below it on the view, as the view was last fitted (see placeUnit). */
    protected unit: Unit | null = null;
    selectedTile: number | null = null;
    /** The step drawn last: the moves are animated only on a step drawn for the first time. */
    private drawnStep = -1;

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
        if (this.resizeObserver === null) {
            this.resizeObserver = new ResizeObserver(() => {
                if (this.lastState) this.render(this.lastState);
            });
            this.resizeObserver.observe(this.container);
        }
        this.clearOf = elements;
        this.fittedKey = '';
    }

    /** Take the drawing out of the view (the viewer changes its renderer, or closes). */
    destroy() {
        this.resizeObserver?.disconnect();
        this.resizeObserver = null;
        this.boardElement?.remove();
        this.boardElement = null;
        this.handLayer?.remove();
        this.handLayer = null;
        this.felt?.remove();
        this.felt = null;
        this.lastState = null;
    }

    /**
     * Fit the board to the view (once keepClearOf has been called): the board
     * and the bottom seat's hand just under it (fitHand, placeHand) make one
     * unit, as large as the room clear of the controls allows (unitRoom), in
     * the middle of the view's height (placeUnit), with no margin around it.
     * On a wide view the unit takes the whole height and the hand comes to the
     * bottom of the view; on a tall view it takes the whole width. The board's
     * felt reaches down under the hand (placeFelt). Renderer3D fits its table
     * instead.
     */
    protected fitView() {
        const board = this.boardElement;
        const width = this.container.clientWidth;
        const height = this.container.clientHeight;
        if (!board || this.clearOf === null || !width || !height) return;
        const hand = this.bottomHand(board);
        const row = hand ? this.handRow(board, hand) : null;
        const key = JSON.stringify([width, height, row]);
        if (this.fittedKey !== key) {
            let side = 0;
            const scale = this.settleScale(width, height, (clear) => {
                const room = this.unitRoom(width, height, clear);
                const fit = row ? this.fitHand(row, room.width, height) : null;
                const handHeight = fit ? fit.height : 0;
                side = Math.min(room.bottom - room.top - handHeight, room.width);
                this.handFit = fit;
                this.unit = this.placeUnit(height, side + handHeight, room);
                return side / this.layout.boardSize;
            });
            const unit = this.unit ?? { top: 0, bottom: height };
            board.style.top = `${unit.top + side / 2}px`;
            board.style.transform = `translate(-50%, -50%) scale(${scale})`;
            this.placeFelt(board, width, height, side, scale);
            this.markHandTop();
            this.fittedKey = key;
        }
        if (hand && this.handFit) this.placeHand(board, hand, this.handFit);
    }

    /**
     * Where the unit (the table and the hand below it) may go, clear of the
     * controls: on a wide view, the whole height, the width of the controls
     * kept free on both sides; on a tall view (taller than wide), the whole
     * width, between the controls at the top and those at the bottom.
     */
    protected unitRoom(width: number, height: number, clear: ClearRects): UnitRoom {
        return height > width
            ? { width, top: clear.top, bottom: height - clear.bottom }
            : { width: width - 2 * clear.inset, top: 0, bottom: height };
    }

    /** The unit, `size` tall, in the middle of the view's height, moved only as far as keeps it in `room`. */
    protected placeUnit(height: number, size: number, room: UnitRoom): Unit {
        const top = Math.max(room.top, Math.min((height - size) / 2, room.bottom - size));
        return { top, bottom: top + size };
    }

    /**
     * The top of the bottom seat's hand on the view, a tile picked out of it
     * included, as --hand-top on the view: a page sets its parts just above
     * the hand with it (the buttons of a game).
     */
    protected markHandTop() {
        const fit = this.handFit;
        const bottom = this.unit?.bottom ?? this.container.clientHeight;
        const top = fit ? bottom - fit.height - SELECTED_RISE * fit.s : bottom;
        this.container.style.setProperty('--hand-top', `${top}px`);
    }

    /**
     * The felt of the board as one piece with the felt under the bottom seat's
     * hand: from the board's top down under the hand, as wide as the board,
     * with the board's light at its centre and its rim; the board itself goes
     * see-through over it. When the unit reaches the bottom of the view, the
     * felt goes on past it (the near edge out of sight, as the 3D table's).
     * `side` is the board's on the screen, `scale` its scale.
     */
    private placeFelt(board: HTMLElement, width: number, height: number, side: number, scale: number) {
        if (!this.felt) {
            this.felt = document.createElement('div');
            this.felt.className = 're-felt';
            this.container.insertBefore(this.felt, board);
        }
        board.classList.add('board-on-felt');
        const unit = this.unit ?? { top: 0, bottom: height };
        const radius = 22 * scale;
        const near = unit.bottom >= height - 0.5 ? height + radius : unit.bottom;
        Object.assign(this.felt.style, {
            left: `${width / 2 - side / 2}px`,
            top: `${unit.top}px`,
            width: `${side}px`,
            height: `${near - unit.top}px`,
            borderRadius: `${radius}px`,
            background: `radial-gradient(circle ${(side / 2) * Math.SQRT2}px at 50% ${side / 2}px, ${COLORS.boardCenter} 0%, ${COLORS.boardEdge} 78%)`,
            boxShadow: `inset 0 0 0 ${10 * scale}px ${COLORS.boardRim}, inset 0 0 ${60 * scale}px rgba(0,0,0,0.45)`,
        });
    }

    /** The hand of the bottom seat (the viewpoint) on the board. */
    protected bottomHand(board: HTMLElement): HTMLElement | null {
        return board.querySelector<HTMLElement>(`[data-player="${this.viewpoint}"]`);
    }

    /**
     * The row of the bottom seat's hand on the board (closed tiles, drawn
     * tile and melds, in the order and spacing of the board), in board px
     * from its centre.
     */
    protected handRow(board: HTMLElement, hand: HTMLElement): HandRow {
        const size = this.layout.boardSize;
        const box = board.getBoundingClientRect();
        const scale = box.width / size;
        const row = hand.getBoundingClientRect();
        const round = (v: number) => Math.round(v * 10) / 10;
        return {
            left: round((row.left - box.left) / scale - size / 2),
            right: round((row.right - box.left) / scale - size / 2),
            bottom: round((row.bottom - box.top) / scale - size / 2),
            height: round(row.height / scale),
        };
    }

    /**
     * The scale of the hand row on the screen: as wide as `width` (the unit's
     * room, see unitRoom) allows with the 13 dealt tiles centred as on the
     * board, but with the tiles no taller than HAND_MAX_SHARE of the view, a
     * tile standing `top` of its face's height taller on the screen (the top
     * drawn above the face in 3D). No margin below the tiles: they stand on
     * the bottom of the unit.
     */
    protected fitHand(row: HandRow, width: number, height: number, top = 0): HandFit {
        const standing = row.height * (1 + top);
        const s = Math.min(
            width / 2 / (Math.max(-row.left, row.right) + HAND_MARGIN),
            (HAND_MAX_SHARE * height) / standing,
        );
        return { s, bottom: row.bottom, height: standing * s, margin: 0 };
    }

    /**
     * Move the bottom seat's hand from the board to the layer over the view,
     * at its scale there (`fit`): its tiles as far from the board's centre
     * line as on the board, times that scale, and its row's bottom fit.margin
     * above the bottom of the unit (just under the board), held there from
     * below, as Renderer3D draws it.
     */
    private placeHand(board: HTMLElement, hand: HTMLElement, fit: HandFit) {
        if (!this.handLayer) {
            this.handLayer = document.createElement('div');
            this.handLayer.className = 're-hand-layer';
            this.container.appendChild(this.handLayer);
        }
        this.handLayer.classList.toggle('re-still', board.classList.contains('re-still'));
        const view = this.container.getBoundingClientRect();
        const box = board.getBoundingClientRect();
        const row = hand.getBoundingClientRect();
        const scale = box.width / this.layout.boardSize;
        const centre = box.left + box.width / 2;
        const height = this.container.clientHeight;
        const below = height - (this.unit?.bottom ?? height);
        Object.assign(hand.style, {
            left: `${centre - view.left + ((row.left - centre) / scale) * fit.s}px`,
            top: 'auto',
            bottom: `${below + fit.margin}px`,
            transformOrigin: '0 100%',
            transform: `scale(${fit.s})`,
        });
        this.handLayer.replaceChildren(hand);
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

    /** The controls over the view, in its -1..1 units and in px from its sides, its top and its bottom. */
    private clearRects(width: number, height: number): ClearRects {
        const box = this.container.getBoundingClientRect();
        const scale = box.width / width || 1;
        let inset = 0;
        let top = 0;
        let bottom = 0;
        const rects = (this.clearOf ?? []).map((el) => {
            const r = el.getBoundingClientRect();
            const x0 = (r.left - box.left) / scale;
            const x1 = (r.right - box.left) / scale;
            const y0 = (r.top - box.top) / scale;
            const y1 = (r.bottom - box.top) / scale;
            inset = Math.max(inset, x0 + x1 < width ? x1 : width - x0);
            if (y0 + y1 < height) top = Math.max(top, y1);
            else bottom = Math.max(bottom, height - y0);
            return {
                left: (2 * x0) / width - 1,
                right: (2 * x1) / width - 1,
                top: 1 - (2 * y0) / height,
                bottom: 1 - (2 * y1) / height,
            };
        });
        return { rects, inset, top, bottom };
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
        // The hand placed apart last time goes; this one's is laid out on the board first.
        this.handLayer?.replaceChildren();

        // Ensure persistent DOM structure exists
        this.ensureBoardStructure(pc);
        const board = this.boardElement!;
        // The same step drawn again (a tile picked out, the view resized) plays no moves again.
        board.classList.toggle('re-still', state.eventIndex === this.drawnStep);
        this.drawnStep = state.eventIndex;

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
                    whiteSpace: 'nowrap',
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
                i === this.viewpoint ? this.selectedTile : null,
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

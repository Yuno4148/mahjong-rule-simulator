import type { LayoutConfig } from '../config';
import type { BoardState } from '../types';
import { Renderer2D } from './renderer_2d';

/** Parts with text, which are not tilted with the table. */
const FLAT_PARTS = '.center-info, .call-overlay, .wait-indicator';

// The board tilts back around a line PIVOT px below its centre, seen from
// PERSPECTIVE px away, and moves up by RAISE px to sit in the middle again.
const PIVOT = 176;
const PERSPECTIVE = 1500;
const TILT_DEG = 28;
const RAISE = 67;

/**
 * The 2D board seen from the bottom seat: the same layout and parts as
 * Renderer2D, with the table and the tiles tilted. The parts with text keep
 * their 2D look, untilted, on a layer above the board at the point where each
 * lies on the tilted table.
 */
export class Renderer3D extends Renderer2D {
    protected boardTransform =
        `translate(-50%, -50%) translateY(${PIVOT - RAISE}px) ` +
        `perspective(${PERSPECTIVE}px) rotateX(${TILT_DEG}deg) translateY(-${PIVOT}px)`;
    private flatLayer: HTMLElement;

    constructor(container: HTMLElement, layout?: LayoutConfig) {
        super(container, layout);
        // No area of its own, so clicks between the parts reach the table.
        this.flatLayer = document.createElement('div');
        Object.assign(this.flatLayer.style, {
            position: 'absolute',
            left: '0',
            top: '0',
            width: '0',
            height: '0',
            zIndex: '100',
        });
        container.appendChild(this.flatLayer);
    }

    render(state: BoardState, debugPanel?: HTMLElement) {
        super.render(state, debugPanel);
        this.liftFlatParts();
    }

    /**
     * Move the parts with text from the tilted board to the flat layer. Each
     * goes in a holder at its point on the table, turned by its seat's angle
     * as in 2D; the part keeps its own transform and animation.
     */
    private liftFlatParts() {
        // Not laid out (hidden): leave the parts on the board until the next render.
        if (!this.container.offsetWidth) return;
        const parts = Array.from(this.boardElement?.querySelectorAll<HTMLElement>(FLAT_PARTS) ?? []);
        // The viewer may scale the container; positions are in its own pixels.
        const box = this.container.getBoundingClientRect();
        const scale = box.width / this.container.offsetWidth || 1;
        const holders = parts.map((el) => {
            const r = el.getBoundingClientRect();
            const holder = document.createElement('div');
            Object.assign(holder.style, {
                position: 'absolute',
                left: `${(r.left + r.width / 2 - box.left) / scale}px`,
                top: `${(r.top + r.height / 2 - box.top) / scale}px`,
                width: '0',
                height: '0',
                transform: `rotate(${getComputedStyle(el).getPropertyValue('--seat-angle').trim() || '0deg'})`,
            });
            return holder;
        });
        parts.forEach((el, i) => {
            Object.assign(el.style, { left: '0', top: '0', transform: 'translate(-50%, -50%)' });
            holders[i].appendChild(el);
        });
        this.flatLayer.replaceChildren(...holders);
    }
}

import type { BoardState } from '../types';

/**
 * Common interface for all renderer implementations (2D, 3D, etc.).
 *
 * Viewers interact with renderers exclusively through this interface,
 * allowing different rendering backends to be swapped in without
 * changing the viewer or game-state logic.
 */
export interface IRenderer {
    /** Index of the player shown at the bottom of the board. */
    viewpoint: number;

    /** The tile of the bottom seat's hand picked out to be discarded (raised), by its index in the hand. */
    selectedTile?: number | null;

    /** Callback fired when the user clicks a player info area to change viewpoint. */
    onViewpointChange: ((pIdx: number) => void) | null;

    /** Callback fired when the user clicks the center info area. */
    onCenterClick: (() => void) | null;

    /** Render the current board state. */
    render(state: BoardState, debugPanel?: HTMLElement): void;

    /** Optional: from now on fit the drawing to the view, clear of the elements over it (the controls). */
    keepClearOf?(elements: HTMLElement[]): void;

    /** Optional: take the drawing out of the view (the viewer changes its renderer, or closes). */
    destroy?(): void;
}

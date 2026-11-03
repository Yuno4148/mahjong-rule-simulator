import { BaseViewer, type RendererKind } from './base_viewer';
import { createLayoutConfig3P, createLayoutConfig4P, type GameConfig, type LayoutConfig } from './config';
import { Renderer2D } from './renderers/renderer_2d';
import { Renderer3D } from './renderers/renderer_3d';
import type { IRenderer } from './renderers/renderer_interface';
import type { MjaiEvent, PlayerConfig } from './types';

/** The viewer with the table drawn in 2D (see Renderer2D) until its switch says otherwise. */
export class Viewer extends BaseViewer {
    /** Create a viewer of this class from an HTMLElement directly (no URL parsing, no containerId). */
    static fromElement(
        el: HTMLElement,
        log: MjaiEvent[],
        initialStep?: number,
        perspective?: number,
        freeze: boolean = false,
        config?: GameConfig,
        layout?: LayoutConfig,
        players?: PlayerConfig[],
        renderer?: RendererKind,
    ): Viewer {
        Viewer._pendingLayout = layout;
        Viewer._pendingElement = el;
        Viewer._pendingPlayers = players;
        try {
            // biome-ignore lint/complexity/noThisInStatic: Viewer3D.fromElement creates a Viewer3D.
            return new this(
                '__fromElement__',
                log,
                initialStep,
                perspective,
                freeze,
                config,
                layout,
                players,
                renderer,
            );
        } finally {
            Viewer._pendingElement = undefined;
            Viewer._pendingLayout = undefined;
            Viewer._pendingPlayers = undefined;
        }
    }

    private static _pendingElement?: HTMLElement;
    private static _pendingLayout?: LayoutConfig;
    private static _pendingPlayers?: PlayerConfig[];

    constructor(
        containerId: string,
        log: MjaiEvent[],
        initialStep?: number,
        perspective?: number,
        freeze: boolean = false,
        config?: GameConfig,
        layout?: LayoutConfig,
        players?: PlayerConfig[],
        renderer?: RendererKind,
    ) {
        let el: HTMLElement;
        let effectiveInitialStep = initialStep;

        if (Viewer._pendingElement) {
            el = Viewer._pendingElement;
        } else {
            const found = document.getElementById(containerId);
            if (!found) throw new Error(`Container #${containerId} not found`);
            el = found;

            if (typeof initialStep !== 'number') {
                const urlParams = new URLSearchParams(window.location.search);
                const eventStepParam = urlParams.get('eventStep');
                if (eventStepParam) {
                    const parsed = parseInt(eventStepParam, 10);
                    if (!Number.isNaN(parsed)) effectiveInitialStep = parsed;
                }
            }
        }

        Viewer._pendingLayout = layout;
        try {
            super({
                container: el,
                log,
                initialStep: effectiveInitialStep,
                perspective,
                freeze,
                config,
                players: players ?? Viewer._pendingPlayers,
                renderer,
            });
        } finally {
            Viewer._pendingLayout = undefined;
        }
    }

    /**
     * The layout given to the constructor, or the one for the player count
     * (which a renderer made later, by the switch, takes).
     */
    protected static layoutFor(gc: GameConfig): LayoutConfig {
        return Viewer._pendingLayout ?? (gc.playerCount === 3 ? createLayoutConfig3P() : createLayoutConfig4P());
    }

    protected createRenderer(viewArea: HTMLElement, gc: GameConfig, kind: RendererKind): IRenderer {
        const layout = Viewer.layoutFor(gc);
        return kind === '3d' ? new Renderer3D(viewArea, layout) : new Renderer2D(viewArea, layout);
    }
}

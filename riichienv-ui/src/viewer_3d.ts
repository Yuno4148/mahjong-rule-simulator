import type { GameConfig } from './config';
import { Renderer3D } from './renderers/renderer_3d';
import type { IRenderer } from './renderers/renderer_interface';
import type { MjaiEvent } from './types';
import { Viewer } from './viewer';

/**
 * The viewer with the table drawn in 3D (see Renderer3D), on the layout of
 * 2D. The view takes the space it is given, whatever the screen's shape, and
 * the playback buttons are one panel in its bottom right corner, beside the hand.
 */
export class Viewer3D extends Viewer {
    protected getLayoutInfo(gc: GameConfig, log: MjaiEvent[]) {
        return { ...super.getLayoutInfo(gc, log), fluid: true, controlsOnView: true };
    }

    protected createRenderer(viewArea: HTMLElement, gc: GameConfig, _log: MjaiEvent[]): IRenderer {
        return new Renderer3D(viewArea, Viewer.layoutFor(gc));
    }
}

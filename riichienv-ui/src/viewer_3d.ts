import type { GameConfig } from './config';
import { Renderer3D } from './renderers/renderer_3d';
import type { IRenderer } from './renderers/renderer_interface';
import type { MjaiEvent } from './types';
import { Viewer } from './viewer';

/** The viewer with the table drawn in 3D (see Renderer3D), on the layout and with the controls of 2D. */
export class Viewer3D extends Viewer {
    protected createRenderer(viewArea: HTMLElement, gc: GameConfig, _log: MjaiEvent[]): IRenderer {
        return new Renderer3D(viewArea, Viewer.layoutFor(gc));
    }
}

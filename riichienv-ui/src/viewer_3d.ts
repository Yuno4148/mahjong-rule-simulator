import type { RendererKind } from './base_viewer';
import { Viewer } from './viewer';

/**
 * The viewer with the table drawn in 3D (see Renderer3D) until its switch
 * says otherwise, on the layout and with the controls of 2D.
 */
export class Viewer3D extends Viewer {
    protected defaultRenderer(): RendererKind {
        return '3d';
    }
}

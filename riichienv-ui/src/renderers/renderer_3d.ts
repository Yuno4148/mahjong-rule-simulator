import {
    AmbientLight,
    type BufferGeometry,
    CanvasTexture,
    DirectionalLight,
    ExtrudeGeometry,
    Group,
    HemisphereLight,
    type Material,
    Matrix4,
    Mesh,
    MeshStandardMaterial,
    NeutralToneMapping,
    OrthographicCamera,
    PCFSoftShadowMap,
    PerspectiveCamera,
    Plane,
    PMREMGenerator,
    Raycaster,
    Scene,
    Shape,
    SRGBColorSpace,
    type Texture,
    Vector2,
    Vector3,
    WebGLRenderer,
} from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import type { LayoutConfig } from '../config';
import { COLORS, FONT } from '../constants';
import { TILES } from '../tiles';
import type { BoardState } from '../types';
import { type HandFit, type HandRow, Renderer2D, type UnitRoom, type ViewRect } from './renderer_2d';

/** Parts with text, shown flat above the table (not drawn in 3D). */
const TEXT_PARTS = '.center-info, .call-overlay, .wait-indicator';

const DEG = Math.PI / 180;
/** Side of the board in px; the table scene uses the same units. */
const BOARD = 800;
/**
 * Tiles: thickness against the height of their face, that of a 28mm tile
 * (28.0 x 20.6 x 16.0 mm), and the radius of the rounded edges, in board px.
 */
const TILE_THICKNESS = 16.0 / 28.0;
const TILE_RADIUS = 3.5;
/** Height of the tops of the thickest tiles on the table: the hands', 56px tall in 2D (hand_renderer.ts). */
const TILE_TOP = 56 * TILE_THICKNESS;
/** Gap between river tiles in 2D (styles.ts .river-row); river tiles fill it so they touch. */
const RIVER_GAP = 2;
/** Height of the tops of the river tiles, 46px tall in 2D (river_renderer.ts), with the gap they fill. */
const RIVER_TOP = (46 + RIVER_GAP) * TILE_THICKNESS;
/**
 * The centre box (center_renderer.ts), one of the parts with text, and the
 * rivers around it, which it keeps CENTRE_GAP from (board px at the table's
 * scale: the design's spacing, about as close as in the reference).
 */
const CENTRE_BOX = '.center-info';
const RIVER = '.river-container';
const CENTRE_GAP = 8;
/** Table camera: from the bottom seat, ELEVATION_DEG above the table. */
const ELEVATION_DEG = 58;
const FOV_DEG = 30;
/** A point of the table scene, in board px: x and z from the centre, y the height. */
type Point = [number, number, number];
/**
 * What the table camera must show, as close as it can: the far edge of the
 * board, the hands of the other seats and the river of the bottom seat.
 */
const VIEW_POINTS: Point[] = [
    [-400, 0, -400],
    [400, 0, -400],
    [-395, TILE_TOP, -330],
    [395, TILE_TOP, -330],
    [-395, TILE_TOP, 330],
    [395, TILE_TOP, 330],
    [-120, TILE_TOP, 290],
    [120, TILE_TOP, 290],
];
/** Margin around what the camera shows, in the view's -1..1 units. */
const VIEW_MARGIN = 0.03;
/** Thickness of the table slab. */
const TABLE_DEPTH = 24;
/**
 * The felt reaches beyond the board by the same margin on all four sides: the
 * least that puts its near edge below the view, under the hand, while its far,
 * left and right edges stay in view (looked for up to TABLE_MARGIN_MAX).
 */
const TABLE_MARGIN_MAX = 1000;
const TABLE_MARGIN_STEP = 10;
/**
 * Distances the table camera tries when fitting the view, from the nearest:
 * by DISTANCE_STEP, then back by DISTANCE_FINE_STEP from the first that fits.
 * Whether the tiles fit is not monotonic in the distance (a seat's hand can
 * pass behind the controls), so the closest is looked for from near to far.
 */
const NEAR_DISTANCE = 300;
const FAR_DISTANCE = 12000;
const DISTANCE_STEP = 40;
const DISTANCE_FINE_STEP = 4;
/**
 * Hand of the bottom seat: drawn apart from the table as in 2D (see
 * Renderer2D.fitHand), standing square to the screen (not leaning). Above
 * each standing tile's face its top is drawn, HAND_TOP_SHARE of the face's
 * height, as in the reference.
 */
const HAND_TOP_SHARE = 0.12;
/** Melds of the bottom seat lie face up, seen from the table camera's height. */
const MELD_TILT_DEG = ELEVATION_DEG;
/** Side of a tile: the body next to its face, then the color of its back's edge. */
const TILE_BODY = '#efe9da';

/** A standing tile of the bottom seat's hand on the screen (px from the view's top left), and its tile on the board. */
interface HandHit {
    left: number;
    right: number;
    top: number;
    bottom: number;
    el: HTMLElement;
}
/** A rectangle of the 2D board, in board px from its centre (far: towards the top seat). */
interface BoardRect {
    left: number;
    right: number;
    far: number;
    near: number;
}
/** A point on the screen, in px from the view's top left. */
interface ScreenPoint {
    x: number;
    y: number;
}
/** A tile laid out by the 2D board: its place and look. */
interface TilePlace {
    tile: string;
    x: number;
    z: number;
    w: number;
    h: number;
    angle: number;
    dark: boolean;
    danger: boolean;
}

/**
 * The table in 3D (WebGL). The 2D board lays the tiles out (hidden); each
 * tile is drawn as a rounded box at its place on a table seen from the bottom
 * seat. The hand of the bottom seat is drawn apart from the table, large and
 * facing the screen, in the order and spacing of 2D. The parts with text keep
 * their 2D look, flat above the table at their points.
 */
export class Renderer3D extends Renderer2D {
    private gl: WebGLRenderer;
    private scene = new Scene();
    private camera: PerspectiveCamera;
    private tableTiles = new Group();
    private tableTop: Mesh | null = null;
    private handScene = new Scene();
    private handCamera: OrthographicCamera;
    private handTiles = new Group();
    private textLayer: HTMLElement;
    private faceTextures = new Map<string, Texture>();
    private geometries = new Map<string, BufferGeometry>();
    private tileMaterials = new Map<string, Material[]>();
    private sideMaterial: MeshStandardMaterial;
    private backMaterial: MeshStandardMaterial;
    private drawQueued = false;
    private destroyed = false;
    /** The standing tiles of the bottom seat's hand on the screen, as last drawn (see pressHandTile). */
    private handHits: HandHit[] = [];

    constructor(container: HTMLElement, layout?: LayoutConfig) {
        super(container, layout);

        this.gl = new WebGLRenderer({ antialias: true, alpha: true });
        this.gl.setPixelRatio(window.devicePixelRatio);
        this.gl.autoClear = false;
        this.gl.shadowMap.enabled = true;
        this.gl.shadowMap.type = PCFSoftShadowMap;
        this.gl.toneMapping = NeutralToneMapping;
        Object.assign(this.gl.domElement.style, { position: 'absolute', left: '0', top: '0' });
        this.gl.domElement.addEventListener('click', (e) => this.pressHandTile(e));
        container.appendChild(this.gl.domElement);

        // No area of its own, so clicks between the parts reach the page.
        this.textLayer = document.createElement('div');
        Object.assign(this.textLayer.style, {
            position: 'absolute',
            left: '0',
            top: '0',
            width: '0',
            height: '0',
            zIndex: '100',
            fontFamily: FONT,
        });
        container.appendChild(this.textLayer);

        const environment = new PMREMGenerator(this.gl).fromScene(new RoomEnvironment(), 0.04).texture;

        // The table: seen in perspective, lit from the sky and by one key light
        // from the upper left that casts shadows, with a room's reflections.
        this.camera = new PerspectiveCamera(FOV_DEG, 1, 10, 2 * FAR_DISTANCE);
        const key = new DirectionalLight(0xffffff, 2.2);
        key.position.set(-450, 1000, 350);
        key.castShadow = true;
        key.shadow.mapSize.set(2048, 2048);
        Object.assign(key.shadow.camera, { left: -520, right: 520, top: 520, bottom: -520, near: 100, far: 3000 });
        key.shadow.bias = -0.0003;
        key.shadow.normalBias = 0.6;
        this.scene.add(new HemisphereLight(0xffffff, 0x1d3b30, 0.9), key, key.target);
        this.scene.environment = environment;
        this.scene.environmentIntensity = 0.45;
        this.scene.add(this.tableTiles);

        // The hand: drawn over the table in screen pixels, without perspective,
        // lit from the front so that the faces are bright and the tops drawn
        // above them darker (about 80% of the face, as in the reference).
        this.handCamera = new OrthographicCamera(-1, 1, 1, -1, 1, 4000);
        this.handCamera.position.set(0, 0, 2000);
        const handKey = new DirectionalLight(0xffffff, 2.0);
        handKey.position.set(-250, 50, 1000);
        this.handScene.add(new AmbientLight(0xcccccc, 1.2), handKey);
        this.handScene.environment = environment;
        this.handScene.environmentIntensity = 0.2;
        this.handScene.add(this.handTiles);

        this.sideMaterial = new MeshStandardMaterial({ map: this.sideTexture(), roughness: 0.4 });
        this.backMaterial = new MeshStandardMaterial({ color: COLORS.tileBack, roughness: 0.45 });
    }

    /**
     * Bring the table camera as close as it can while `tiles` and `edges` stay
     * in view above the hand (handShare of the view's height), and `tiles` out
     * of the `clear` rectangles (in the view's -1..1 units): for each distance,
     * aim so that they sit in the middle of that band; take the closest
     * distance where they fit. False when they fit at no distance.
     */
    private fitCamera(handShare: number, tiles: Point[], edges: Point[], clear: ViewRect[]): boolean {
        const camera = this.camera;
        const top = 1 - VIEW_MARGIN;
        const bottom = -1 + 2 * handShare + VIEW_MARGIN;
        const points = [...tiles, ...edges];
        const place = (distance: number, aim: number) => {
            const e = ELEVATION_DEG * DEG;
            camera.position.set(0, distance * Math.sin(e), aim + distance * Math.cos(e));
            camera.lookAt(0, 0, aim);
            camera.updateMatrixWorld();
        };
        const project = (ps: Point[]) => ps.map(([x, y, z]) => new Vector3(x, y, z).project(camera));
        const aimAt = (distance: number) => {
            // Aiming nearer to the bottom seat moves the table up the view.
            let lo = -FAR_DISTANCE;
            let hi = FAR_DISTANCE;
            for (let i = 0; i < 50; i++) {
                const aim = (lo + hi) / 2;
                place(distance, aim);
                const ys = project(points).map((p) => p.y);
                if ((Math.min(...ys) + Math.max(...ys)) / 2 > (top + bottom) / 2) hi = aim;
                else lo = aim;
            }
            return (lo + hi) / 2;
        };
        const fits = (distance: number) => {
            place(distance, aimAt(distance));
            const ps = project(points);
            const inView = ps.every((p) => Math.abs(p.x) <= top && p.y <= top && p.y >= bottom);
            const covered = project(tiles).some((p) =>
                clear.some((r) => p.x > r.left && p.x < r.right && p.y > r.bottom && p.y < r.top),
            );
            return inView && !covered;
        };
        for (let d = NEAR_DISTANCE; d <= FAR_DISTANCE; d += DISTANCE_STEP) {
            if (!fits(d)) continue;
            let closest = d;
            for (let fine = d - DISTANCE_FINE_STEP; fine > d - DISTANCE_STEP; fine -= DISTANCE_FINE_STEP) {
                if (fits(fine)) closest = fine;
            }
            place(closest, aimAt(closest));
            return true;
        }
        return false;
    }

    /** Where the bottom of the view meets the table (z), as the camera stands. */
    private viewBottomZ(): number {
        const ray = new Raycaster();
        ray.setFromCamera(new Vector2(0, -1), this.camera);
        const p = new Vector3();
        return ray.ray.intersectPlane(new Plane(new Vector3(0, 1, 0), 0), p) ? p.z : Number.POSITIVE_INFINITY;
    }

    /**
     * Fit the camera and the table together: the least margin of felt around
     * the board that, with the camera fitted to keep the felt's far, left and
     * right edges in view, puts its near edge below the view. Returns the margin.
     */
    private fitTableAndCamera(handShare: number, clear: ViewRect[]): number {
        const edges = (margin: number): Point[] => {
            const r = BOARD / 2 + margin;
            return [
                [-r, 0, -r],
                [r, 0, -r],
                [-r, 0, 0],
                [r, 0, 0],
            ];
        };
        const nearEdgeHidden = (margin: number) =>
            this.fitCamera(handShare, VIEW_POINTS, edges(margin), clear) && this.viewBottomZ() <= BOARD / 2 + margin;
        for (let margin = 0; margin <= TABLE_MARGIN_MAX; margin += TABLE_MARGIN_STEP) {
            if (nearEdgeHidden(margin)) return margin;
        }
        // No margin does it: keep the tiles in view and reach the bottom of the view.
        this.fitCamera(handShare, VIEW_POINTS, [], clear);
        return Math.max(0, this.viewBottomZ() - BOARD / 2);
    }

    render(state: BoardState, debugPanel?: HTMLElement) {
        // The 2D board lays the tiles out, and the view is fitted (fitView).
        super.render(state, debugPanel);
        const board = this.boardElement;
        const width = this.container.clientWidth;
        const height = this.container.clientHeight;
        if (!board || !width || !height) return;
        const hand = this.bottomHand(board);
        const handRow = this.handFit;
        // The bottom of the unit (under the hand), and its height above the bottom of the view.
        const unitBottom = this.unit?.bottom ?? height;
        this.tableTiles.clear();
        this.handTiles.clear();
        this.handHits = [];
        for (const el of board.querySelectorAll<HTMLElement>('.tile-layer')) {
            if (el.closest(TEXT_PARTS)) continue;
            const p = this.tilePlace(board, el);
            if (hand && handRow && hand.contains(el)) {
                const standing = hand.firstElementChild?.contains(el) ?? false;
                this.handTiles.add(this.handTileMesh(p, standing, handRow, height, height - unitBottom));
                if (standing) this.handHits.push(this.handHit(p, handRow, width, unitBottom, el));
            } else {
                this.tableTiles.add(this.tableTileMesh(p));
            }
        }
        this.liftTextParts(board);
        this.draw();
    }

    /** Take the table out of the view (the viewer changes its renderer, or closes) and free what WebGL holds. */
    destroy() {
        super.destroy();
        this.destroyed = true;
        this.gl.dispose();
        this.gl.forceContextLoss();
        this.gl.domElement.remove();
        this.textLayer.remove();
        for (const geometry of this.geometries.values()) geometry.dispose();
        for (const texture of this.faceTextures.values()) texture.dispose();
        for (const materials of this.tileMaterials.values()) for (const m of materials) m.dispose();
        this.sideMaterial.map?.dispose();
    }

    /** Where a standing tile of the bottom seat's hand is on the screen (as handTileMesh puts it), `unitBottom` the bottom of the unit. */
    private handHit(p: TilePlace, row: HandFit, width: number, unitBottom: number, el: HTMLElement): HandHit {
        const half = (p.h / 2) * (1 + HAND_TOP_SHARE) * row.s;
        const lift = (row.bottom - (p.z + p.h / 2)) * row.s;
        const y = unitBottom - row.margin - lift - half;
        const x = width / 2 + p.x * row.s;
        return { left: x - (p.w / 2) * row.s, right: x + (p.w / 2) * row.s, top: y - half, bottom: y + half, el };
    }

    /**
     * A click on a standing tile of the bottom seat's hand goes to that tile
     * on the board (hidden, under the table), as a click on it in 2D would:
     * a page finds the tile pressed there (data-index), in 2D and 3D alike.
     */
    private pressHandTile(e: MouseEvent) {
        const view = this.container.getBoundingClientRect();
        const x = e.clientX - view.left;
        const y = e.clientY - view.top;
        const hit = this.handHits.find((h) => x >= h.left && x <= h.right && y >= h.top && y <= h.bottom);
        hit?.el.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    }

    /**
     * Fit the table to the view, not the 2D board: the board only lays the
     * tiles out, hidden (and without its animations), and the table is fitted
     * to the view and to the bottom seat's hand row on the board.
     */
    protected fitView() {
        const board = this.boardElement;
        const width = this.container.clientWidth;
        const height = this.container.clientHeight;
        if (!board || !width || !height) return;
        board.classList.add('board-webgl');
        const hand = this.bottomHand(board);
        this.fitTable(width, height, hand ? this.handRow(board, hand) : null);
    }

    /**
     * Fit the view to its size and the hand row: the renderer, the cameras,
     * the table, the hand's scale (handFit), the unit of the table and the
     * hand below it (see Renderer2D.fitView), and the scale of the parts over
     * the view (the table's scale on the screen), which the controls take
     * while the tiles keep clear of them (settleScale). On a wide view the
     * table takes the whole view and the hand its bottom; on a tall one the
     * unit goes where fitTall puts it.
     */
    private fitTable(width: number, height: number, row: HandRow | null) {
        const key = JSON.stringify([width, height, row]);
        if (this.fittedKey === key) return;
        this.gl.setSize(width, height);
        let hand: HandFit | null = null;
        let margin = 0;
        this.settleScale(width, height, (clear) => {
            const room = this.unitRoom(width, height, clear);
            const fit = row ? this.fitHand(row, room.width, height, HAND_TOP_SHARE) : null;
            hand = fit;
            if (height > width) {
                margin = this.fitTall(width, height, fit ? fit.height : 0, room);
            } else {
                this.cameraOver(width, height);
                margin = this.fitTableAndCamera(fit ? fit.height / height : 0, clear.rects);
                this.unit = { top: 0, bottom: height };
            }
            return this.tableScale(width);
        });
        this.setTable(margin);
        Object.assign(this.handCamera, { left: -width / 2, right: width / 2, top: height / 2, bottom: -height / 2 });
        this.handCamera.updateProjectionMatrix();
        this.fittedKey = key;
        this.handFit = hand;
        this.markHandTop();
    }

    /** The table camera drawing over a whole view `width` by `height` (no view offset). */
    private cameraOver(width: number, height: number) {
        this.camera.clearViewOffset();
        this.camera.aspect = width / height;
        this.camera.updateProjectionMatrix();
    }

    /**
     * Fit the table on a tall view: the unit of the table and the hand below
     * it as wide as the view, in the middle of its height (placeUnit), and the
     * felt reaching just under the hand, where its near edge shows. The camera
     * is fitted to the most room the table can have above the hand, `stage`
     * tall; the table's height in the unit is what its tiles and edges then
     * take, with the view's margin above and below, and the camera's picture
     * is moved to the table's place in the unit (a view offset). Returns the
     * margin of felt around the board: the least that puts the near edge
     * under the hand.
     */
    private fitTall(width: number, height: number, handHeight: number, room: UnitRoom): number {
        const camera = this.camera;
        const stage = room.bottom - room.top - handHeight;
        const pad = (VIEW_MARGIN / 2) * stage;
        // A point of the scene on the camera's picture, in px from its top.
        const rowOf = ([x, y, z]: Point) => ((1 - new Vector3(x, y, z).project(camera).y) / 2) * stage;
        for (let margin = 0; ; margin += TABLE_MARGIN_STEP) {
            this.cameraOver(width, stage);
            const r = BOARD / 2 + margin;
            const edges: Point[] = [
                [-r, 0, -r],
                [r, 0, -r],
                [-r, 0, 0],
                [r, 0, 0],
            ];
            this.fitCamera(0, VIEW_POINTS, edges, []);
            const rows = [...VIEW_POINTS, ...edges].map(rowOf);
            const top = Math.min(...rows) - pad;
            const unit = this.placeUnit(height, Math.max(...rows) + pad - top + handHeight, room);
            const near = rowOf([0, 0, r]) - top + unit.top;
            if (near >= unit.bottom || margin >= TABLE_MARGIN_MAX) {
                this.unit = unit;
                camera.setViewOffset(width, stage, 0, top - unit.top, width, height);
                return margin;
            }
        }
    }

    /** The table's scale on the screen: its width at its centre against the 2D board's. */
    private tableScale(width: number): number {
        const left = new Vector3(-BOARD / 2, TILE_TOP, 0).project(this.camera);
        const right = new Vector3(BOARD / 2, TILE_TOP, 0).project(this.camera);
        return ((right.x - left.x) / 2) * (width / BOARD);
    }

    /** Place of a tile the 2D board laid out, in board px from its centre. */
    private tilePlace(board: HTMLElement, el: HTMLElement): TilePlace {
        const box = board.getBoundingClientRect();
        const scale = box.width / BOARD;
        const r = el.getBoundingClientRect();
        // Turn and size from the transforms between the tile and the board.
        let angle = 0;
        let size = 1;
        for (let n: Element | null = el; n && n !== board; n = n.parentElement) {
            const t = getComputedStyle(n).transform;
            if (t && t !== 'none') {
                const m = new DOMMatrix(t);
                angle += Math.atan2(m.b, m.a);
                size *= Math.hypot(m.a, m.b);
            }
        }
        const gap = el.closest('.river-container') ? RIVER_GAP : 0;
        return {
            tile: el.dataset.tile ?? 'back',
            x: (r.left + r.width / 2 - box.left) / scale - BOARD / 2,
            z: (r.top + r.height / 2 - box.top) / scale - BOARD / 2,
            w: el.offsetWidth * size + gap,
            h: el.offsetHeight * size + gap,
            angle,
            dark: !!el.closest('.tsumogiri'),
            danger: !!el.closest('.danger'),
        };
    }

    private tableTileMesh(p: TilePlace): Mesh {
        const depth = p.h * TILE_THICKNESS;
        const mesh = new Mesh(this.tileGeometry(p.w, depth, p.h), this.materialsFor(p));
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        mesh.rotation.y = -p.angle;
        mesh.position.set(p.x, depth / 2, p.z);
        return mesh;
    }

    /**
     * A tile of the bottom seat's hand, in screen pixels: its place in the
     * 2D row, scaled as handRow says, on the bottom of the unit, `floor` above
     * the bottom of the view. Closed tiles stand square to the screen, their
     * tops drawn above their faces (the back raised over the face,
     * HAND_TOP_SHARE of the face's height); melds lie face up.
     */
    private handTileMesh(p: TilePlace, standing: boolean, row: HandFit, height: number, floor: number): Mesh {
        const s = row.s;
        const depth = p.h * TILE_THICKNESS;
        const mesh = new Mesh(this.tileGeometry(p.w, depth, p.h), this.materialsFor(p));
        mesh.scale.setScalar(s);
        const tilt = (standing ? 90 : MELD_TILT_DEG) * DEG;
        mesh.rotation.set(tilt, -p.angle, 0);
        // Half of the height the tile takes on the screen: a standing one's face and the top above it.
        const half = standing
            ? (p.h / 2) * (1 + HAND_TOP_SHARE) * s
            : ((depth / 2) * Math.abs(Math.cos(tilt)) + (p.h / 2) * Math.abs(Math.sin(tilt))) * s;
        const lift = (row.bottom - (p.z + p.h / 2)) * s;
        mesh.position.set(p.x * s, -height / 2 + floor + row.margin + lift + half, 0);
        if (standing) {
            // Raise the back over the face, the face left as it is: y' = y - k z (z towards the screen).
            const k = HAND_TOP_SHARE / TILE_THICKNESS;
            mesh.updateMatrix();
            mesh.matrix.premultiply(new Matrix4().set(1, 0, 0, 0, 0, 1, -k, 0, 0, 0, 1, 0, 0, 0, 0, 1));
            mesh.matrixAutoUpdate = false;
        }
        return mesh;
    }

    private tileGeometry(w: number, depth: number, h: number): BufferGeometry {
        const key = `${w.toFixed(1)}x${depth.toFixed(1)}x${h.toFixed(1)}`;
        let g = this.geometries.get(key);
        if (!g) {
            g = new RoundedBoxGeometry(w, depth, h, 3, TILE_RADIUS);
            this.geometries.set(key, g);
        }
        return g;
    }

    /** Materials of the box faces: right, left, top (the face), bottom (the back), front, rear. */
    private materialsFor(p: TilePlace): Material[] {
        const key = `${p.tile}|${p.dark}|${p.danger}`;
        let mats = this.tileMaterials.get(key);
        if (!mats) {
            const face =
                p.tile === 'back'
                    ? this.backMaterial
                    : new MeshStandardMaterial({
                          map: this.faceTexture(p.tile),
                          color: p.danger ? 0xff9090 : p.dark ? 0xb4b4b4 : 0xffffff,
                          roughness: 0.3,
                      });
            const side = this.sideMaterial;
            mats = [side, side, face, this.backMaterial, side, side];
            this.tileMaterials.set(key, mats);
        }
        return mats;
    }

    /** The face of a tile: the tile image (300x400) and its symbol, as in 2D. */
    private faceTexture(tile: string): Texture {
        const cached = this.faceTextures.get(tile);
        if (cached) return cached;
        const canvas = document.createElement('canvas');
        canvas.width = 600;
        canvas.height = 800;
        const g = canvas.getContext('2d')!;
        g.fillStyle = '#f5f0eb';
        g.fillRect(0, 0, canvas.width, canvas.height);
        const texture = new CanvasTexture(canvas);
        texture.colorSpace = SRGBColorSpace;
        texture.anisotropy = this.gl.capabilities.getMaxAnisotropy();
        this.faceTextures.set(tile, texture);
        Promise.all([svgImage(TILES.front), svgImage(TILES[tile] ?? TILES.blank)]).then(([front, symbol]) => {
            g.drawImage(front, 0, 0, canvas.width, canvas.height);
            const s = 0.85;
            const w = canvas.width * s;
            const h = canvas.height * s;
            g.drawImage(symbol, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
            texture.needsUpdate = true;
            this.draw();
        });
        return texture;
    }

    /** The sides of a tile: the body next to the face, then the gold of the back's edge. */
    private sideTexture(): Texture {
        const canvas = document.createElement('canvas');
        canvas.width = 4;
        canvas.height = 64;
        const g = canvas.getContext('2d')!;
        g.fillStyle = TILE_BODY;
        g.fillRect(0, 0, 4, 38);
        g.fillStyle = COLORS.tileBackEdge;
        g.fillRect(0, 38, 4, 26);
        const texture = new CanvasTexture(canvas);
        texture.colorSpace = SRGBColorSpace;
        return texture;
    }

    /** Put the table with `margin` of felt around the board in place of the one before. */
    private setTable(margin: number) {
        if (this.tableTop) {
            this.scene.remove(this.tableTop);
            this.tableTop.geometry.dispose();
            for (const m of this.tableTop.material as MeshStandardMaterial[]) {
                m.map?.dispose();
                m.dispose();
            }
        }
        this.tableTop = this.table(BOARD + 2 * margin);
        this.scene.add(this.tableTop);
    }

    /** The table: a slab with rounded corners, `side` wide, its top the felt of the 2D board. */
    private table(side: number): Mesh {
        const half = side / 2;
        const r = 22;
        const shape = new Shape();
        shape.moveTo(-half + r, -half);
        shape.lineTo(half - r, -half);
        shape.quadraticCurveTo(half, -half, half, -half + r);
        shape.lineTo(half, half - r);
        shape.quadraticCurveTo(half, half, half - r, half);
        shape.lineTo(-half + r, half);
        shape.quadraticCurveTo(-half, half, -half, half - r);
        shape.lineTo(-half, -half + r);
        shape.quadraticCurveTo(-half, -half, -half + r, -half);
        const geometry = new ExtrudeGeometry(shape, { depth: TABLE_DEPTH, bevelEnabled: false, curveSegments: 8 });
        geometry.rotateX(-Math.PI / 2);
        geometry.translate(0, -TABLE_DEPTH, 0);

        const canvas = document.createElement('canvas');
        canvas.width = 1024;
        canvas.height = 1024;
        const g = canvas.getContext('2d')!;
        // The gradient spans the board as in 2D; beyond it the felt keeps the edge color.
        const c = canvas.width / 2;
        const felt = g.createRadialGradient(c, c, 0, c, c, ((c * BOARD) / side) * Math.SQRT2 * 0.78);
        felt.addColorStop(0, COLORS.boardCenter);
        felt.addColorStop(1, COLORS.boardEdge);
        g.fillStyle = felt;
        g.fillRect(0, 0, canvas.width, canvas.height);
        g.strokeStyle = COLORS.boardRim;
        g.lineWidth = (20 * canvas.width) / side;
        g.strokeRect(0, 0, canvas.width, canvas.height);
        const texture = new CanvasTexture(canvas);
        texture.colorSpace = SRGBColorSpace;
        texture.repeat.set(1 / side, 1 / side);
        texture.offset.set(0.5, 0.5);

        const mesh = new Mesh(geometry, [
            new MeshStandardMaterial({ map: texture, roughness: 0.95 }),
            new MeshStandardMaterial({ color: COLORS.boardRim, roughness: 0.8 }),
        ]);
        mesh.receiveShadow = true;
        return mesh;
    }

    /**
     * Move the parts with text from the hidden board to the flat layer, each
     * at the point where its 2D place appears on the 3D table, turned by its
     * seat's angle as in 2D, and sized by the table's scale on the screen, so
     * that they keep their size against the table as in 2D. The centre box
     * goes where centreBoxPlace says.
     */
    private liftTextParts(board: HTMLElement) {
        const size = this.tableScale(this.container.clientWidth);
        const parts = Array.from(board.querySelectorAll<HTMLElement>(TEXT_PARTS));
        const holders = parts.map((el) => {
            const r = this.boardRect(board, el);
            const { at, scale } = el.matches(CENTRE_BOX)
                ? this.centreBoxPlace(board, r, size)
                : { at: this.onScreen((r.left + r.right) / 2, TILE_TOP, (r.far + r.near) / 2), scale: size };
            const holder = document.createElement('div');
            Object.assign(holder.style, {
                position: 'absolute',
                left: `${at.x}px`,
                top: `${at.y}px`,
                width: '0',
                height: '0',
                transform: `rotate(${getComputedStyle(el).getPropertyValue('--seat-angle').trim() || '0deg'}) scale(${scale})`,
            });
            return holder;
        });
        parts.forEach((el, i) => {
            Object.assign(el.style, { left: '0', top: '0', transform: 'translate(-50%, -50%)' });
            holders[i].appendChild(el);
        });
        this.textLayer.replaceChildren(...holders);
    }

    /**
     * The centre box, flat as the other parts with text: the largest square
     * that fits between the foot of the far river and the tops of the near one
     * (which stand up the screen towards it), CENTRE_GAP from each, `size`
     * being the table's scale. The table's depth looks shorter than its width,
     * so that space is what limits the square.
     */
    private centreBoxPlace(board: HTMLElement, r: BoardRect, size: number): { at: ScreenPoint; scale: number } {
        const rivers = Array.from(board.querySelectorAll<HTMLElement>(RIVER), (el) => this.boardRect(board, el)).filter(
            (river) => river.left < r.right && river.right > r.left,
        );
        const feet = rivers.filter((river) => river.near <= r.far).map((river) => river.near);
        const tops = rivers.filter((river) => river.far >= r.near).map((river) => river.far);
        const x = (r.left + r.right) / 2;
        const top = this.onScreen(x, 0, feet.length ? Math.max(...feet) : r.far).y;
        const bottom = this.onScreen(x, RIVER_TOP, tops.length ? Math.min(...tops) : r.near).y;
        return {
            at: { x: this.onScreen(x, 0, (r.far + r.near) / 2).x, y: (top + bottom) / 2 },
            scale: (bottom - top - 2 * CENTRE_GAP * size) / (r.near - r.far),
        };
    }

    /** Place of an element of the 2D board, in board px from its centre (far: towards the top seat). */
    private boardRect(board: HTMLElement, el: HTMLElement): BoardRect {
        const box = board.getBoundingClientRect();
        const scale = box.width / BOARD;
        const r = el.getBoundingClientRect();
        return {
            left: (r.left - box.left) / scale - BOARD / 2,
            right: (r.right - box.left) / scale - BOARD / 2,
            far: (r.top - box.top) / scale - BOARD / 2,
            near: (r.bottom - box.top) / scale - BOARD / 2,
        };
    }

    /** A point of the table scene on the screen, in px from the view's top left. */
    private onScreen(x: number, y: number, z: number): ScreenPoint {
        const p = new Vector3(x, y, z).project(this.camera);
        return { x: ((p.x + 1) / 2) * this.container.clientWidth, y: ((1 - p.y) / 2) * this.container.clientHeight };
    }

    /** Draw the table, then the hand over it, on the next frame (once, however often it is asked). */
    private draw() {
        if (this.drawQueued || this.destroyed) return;
        this.drawQueued = true;
        requestAnimationFrame(() => {
            this.drawQueued = false;
            if (this.destroyed) return;
            this.gl.clear();
            this.gl.render(this.scene, this.camera);
            this.gl.clearDepth();
            this.gl.render(this.handScene, this.handCamera);
        });
    }
}

function svgImage(svg: string): Promise<HTMLImageElement> {
    const img = new Image();
    img.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
    return img.decode().then(() => img);
}

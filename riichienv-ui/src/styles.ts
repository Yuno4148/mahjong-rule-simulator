import { COLORS, FONT, SELECTED_RISE } from './constants';

export const VIEWER_CSS = `
    .mahjong-board {
        position: relative;
        width: 100%;
        aspect-ratio: 1/1;
        max-width: 900px;
        margin: 0 auto;
        background: radial-gradient(circle at 50% 50%, ${COLORS.boardCenter} 0%, ${COLORS.boardEdge} 78%);
        box-shadow: inset 0 0 0 10px ${COLORS.boardRim}, inset 0 0 60px rgba(0,0,0,0.45);
        border-radius: 22px;
        overflow: hidden;
        font-size: 14px;
        color: white;
        font-family: ${FONT};
        box-sizing: border-box;
        user-select: none;
        -webkit-user-select: none;
        -moz-user-select: none;
        -ms-user-select: none;
        contain: strict;
    }
    .mahjong-board svg { width: 100%; height: 100%; display: block; }
    .mahjong-board .center-info svg { width: auto; height: 100%; }
    
    .tile-layer {
        position: relative;
        width: 100%;
        height: 100%;
        contain: layout style;
    }
    .tile-bg, .tile-fg {
        position: absolute;
        top: 0; 
        left: 0;
        width: 100%;
        height: 100%;
    }
    .tile-bg { 
        z-index: 1; 
        border-radius: 4px;
        /* A dark line where tiles meet, so each tile stands out. */
        box-shadow: 0 0 0 1px rgba(0,0,0,0.55), 1px 1px 2px rgba(0,0,0,0.3);
    }
    .tile-back {
        background: ${COLORS.tileBack};
        border-bottom: 4px solid ${COLORS.tileBackEdge};
    }
    .tile-fg { 
        z-index: 2; 
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .tile-fg svg {
        width: 85% !important;
        height: 85% !important;
    }
    
    .river-container {
        display: flex;
        flex-direction: column;
        gap: 2px;
        width: 214px; /* Fixed width: 6 * 34px + 5 * 2px = 214px */
        height: auto;
        min-height: 142px; /* Fixed min-height: 3 * 46px + 2 * 2px = 142px */
        justify-content: start;
        align-content: start;
        contain: layout style;
    }
    .river-row {
        display: flex;
        gap: 2px;
    }
    
    /* A tile discarded right after it was drawn. */
    .tsumogiri {
        filter: brightness(0.7);
    }

    .tile-rotated {
        transform: rotate(90deg);
        transform-origin: center center;
    }

    /* A tile of the bottom seat's hand picked out to be discarded (pressed once): raised from the row. */
    .selected-tile {
        transform: translateY(-${SELECTED_RISE}px);
    }

    /* The same step drawn again (a tile picked out, the view resized): its moves are not played again. */
    .re-still * {
        animation: none !important;
    }

    /* 2D: the board lies on its felt (Renderer2D.placeFelt), which reaches down under the bottom seat's hand. */
    .mahjong-board.board-on-felt {
        background: transparent;
        box-shadow: none;
    }
    .re-felt {
        position: absolute;
        pointer-events: none;
    }

    .center-info {
        transition: background-color 0.2s;
    }
    .center-info:hover {
        background-color: ${COLORS.centerInfoHover} !important;
    }

    @keyframes tsumo-enter {
        0% {
            opacity: 0;
            transform: translateY(-50px);
        }
        100% {
            opacity: 1;
            transform: translateY(0);
        }
    }

    .tsumo-anim {
        animation: tsumo-enter 0.2s ease-out forwards;
    }

    @keyframes dahai-enter {
        0% {
            opacity: 1;
            transform: translate(var(--dx), var(--dy));
        }
        100% {
            transform: translate(0, var(--target-y, 0));
        }
    }

    .dahai-anim {
        animation: dahai-enter 0.2s ease-out forwards;
    }

    @keyframes sort-slide {
        0% {
            transform: translateX(var(--sort-dx));
        }
        100% {
            transform: translateX(0);
        }
    }

    .sort-anim {
        /* Delay 200ms, Duration 200ms. Fill mode both/backwards ensures start state is held during delay */
        animation: sort-slide 0.2s ease-out 0.2s backwards;
    }

    .dahai-arrow {
        position: absolute;
        bottom: -8px; 
        left: 50%;
        transform: translateX(-50%);
        width: 0; 
        height: 0; 
        border-left: 5px solid transparent;
        border-right: 5px solid transparent;
        border-bottom: 6px solid white; /* Pointing UP at the tile */
        z-index: 101;
        animation: fade-in 0.2s ease-out 0.2s backwards;
    }

    @keyframes fade-in {
        from { opacity: 0; }
        to { opacity: 1; }
    }

    @keyframes popIn {
        0% {
            opacity: 0;
            transform: translate(-50%, -50%) scale(0.5);
        }
        100% {
            opacity: 1;
            transform: translate(-50%, -50%) scale(1);
        }
    }

    .call-overlay {
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        font-size: 3em;
        font-weight: bold;
        white-space: nowrap;
        color: white;
        text-shadow: 0 0 5px #ff0000, 0 0 10px #000;
        padding: 10px 30px;
        background: rgba(0,0,0,0.6);
        border-radius: 10px;
        border: 2px solid white;
        z-index: 100;
        pointer-events: none;
        animation: popIn 0.2s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    }

    .icon-btn {
        width: 46px;
        height: 46px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: transparent;
        color: white;
        border: 0px solid #666;
        border-radius: 8px;
        cursor: pointer;
        user-select: none;
        transition: background-color 0.2s, border-color 0.2s, box-shadow 0.2s;
        font-size: 20px;
    }
    .icon-btn:hover {
        background: rgba(255, 255, 255, 0.1);
        border-color: #999;
    }
    .icon-btn:active {
        transform: translateY(1px);
        background: rgba(255, 255, 255, 0.2);
    }
    .active-btn {
        background: var(--accent, #0e6a51) !important;
        border-color: var(--accent, #0e6a51) !important;
        color: var(--accent-ink, #ffffff) !important;
    }

    .debug-panel {
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 180px;
        background: rgba(0, 0, 0, 0.85);
        color: #0f0;
        font-family: 'Consolas', 'Monaco', monospace;
        font-size: 13px;
        padding: 15px;
        overflow-y: auto;
        z-index: 200;
        display: none; /* Controlled by JS */
        box-sizing: border-box;
        border-bottom: 1px solid #333;
    }

    .re-modal-overlay {
        position: absolute; /* Changed from fixed to absolute */
        top: 0; left: 0;
        width: 100%;
        height: 100%;
        box-sizing: border-box;
        background: rgba(0,0,0,0.6);
        z-index: 2000; /* Increased z-index */
        font-family: ${FONT};
        display: flex;
        align-items: center;
        justify-content: center;
        animation: fade-in 0.3s;
    }
    .re-modal-title { 
        font-size: 1.5em; 
        font-weight: bold; 
        margin-bottom: 10px; 
        border-bottom: 1px solid ${COLORS.panelLine}; 
        padding-bottom: 5px; 
    }
    .re-modal-content {
        background: ${COLORS.modalBackground};
        color: #fff;
        padding: 20px;
        border-radius: 12px;
        max-width: 95%;
        width: fit-content;
        max-height: 90%;
        min-width: 400px;
        overflow-y: auto;
        box-shadow: 0 4px 12px rgba(0,0,0,0.6);
        border: 1px solid ${COLORS.panelLine};
        -webkit-backdrop-filter: blur(8px);
        backdrop-filter: blur(8px);
        text-align: left;
    }
    /*
     * The result of a hand: a frame of one shape (16:10) and one share of the
     * view on every screen (its size in units of the view, cqw and cqh of the
     * overlay); what is in it is sized by the frame (cqh: a hundredth of the
     * frame's height, in the grid inside it), so it looks the same on every
     * screen. Each row fits what is in it, however much: the tiles are zoomed
     * to their row and the yaku and points take the largest size of text
     * that fits.
     */
    .re-result-overlay { container-type: size; }
    .re-result {
        position: relative;
        container-type: size;
        width: min(92cqw, 148cqh);
        aspect-ratio: 16 / 10;
        box-sizing: border-box;
        overflow: hidden;
        color: #fff;
        background: ${COLORS.modalBackground};
        border: 1px solid ${COLORS.panelLine};
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.6);
        -webkit-backdrop-filter: blur(8px);
        backdrop-filter: blur(8px);
        font-variant-numeric: tabular-nums;
    }
    .re-result-grid {
        box-sizing: border-box;
        height: 100%;
        padding: 3.2cqh 4.3cqh;
        display: grid;
        grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
        grid-template-rows: 9.7cqh 17.3cqh minmax(0, 1fr);
        gap: 2.7cqh 4.3cqh;
    }
    /* The head: ツモ or ロン, the round and its counters; the dora indicators in the rest. */
    .re-result-head {
        grid-column: 1 / -1;
        display: flex;
        align-items: center;
        gap: 3cqh;
        min-width: 0;
        padding-bottom: 1.5cqh;
        border-bottom: 1px solid ${COLORS.panelLine};
    }
    .re-result-what { flex: none; font-size: 6cqh; font-weight: 700; line-height: 1; }
    .re-result-round { flex: none; font-size: 3.4cqh; color: ${COLORS.textMuted}; }
    .re-result-dora { flex: 1; align-self: stretch; min-width: 0; display: flex; justify-content: flex-end; align-items: center; overflow: hidden; }
    .re-result-pager { flex: none; display: flex; align-items: center; gap: 1.5cqh; font-size: 3cqh; color: ${COLORS.textMuted}; }
    .re-nav { width: 5cqh; height: 5cqh; display: flex; cursor: pointer; }
    .re-nav-off { opacity: 0.3; cursor: default; }
    .re-nav svg { width: 100%; height: 100%; }
    .re-result-hand { grid-column: 1 / -1; display: flex; align-items: center; min-height: 0; min-width: 0; overflow: hidden; }
    .re-result-strip { display: flex; align-items: flex-end; gap: 16px; flex: none; }
    .re-strip-group { display: flex; align-items: flex-end; }
    .re-strip-dora { align-items: center; }
    .re-strip-label { font-size: 22px; color: ${COLORS.textMuted}; margin-right: 8px; }
    /* Where the points come from: the yaku, then what they come to; sizes in em of the fitted text. */
    .re-result-cause { min-height: 0; overflow: hidden; display: flex; flex-direction: column; gap: 0.6em; font-weight: 500; line-height: 1.4; }
    .re-yaku, .re-value { list-style: none; padding: 0; margin: 0; }
    .re-yaku.re-yaku-two { columns: 2; column-gap: 1em; }
    .re-yaku li, .re-value li { display: flex; align-items: center; justify-content: space-between; gap: 0.6em; padding: 0.2em 0; break-inside: avoid; }
    .re-yaku li { border-bottom: 1px solid ${COLORS.panelLine}; }
    .re-value { border-top: 1px solid ${COLORS.accentOnDark}; padding-top: 0.2em; }
    .re-value-name { display: flex; align-items: center; gap: 0.5em; color: ${COLORS.textMuted}; }
    .re-value-name .limit-banner { margin: 0; padding: 0.1em 0.5em; border-radius: 0.3em; font-size: 0.85em; letter-spacing: 0; }
    .re-value-hand .re-value-num { font-size: 2em; font-weight: 700; line-height: 1.1; }
    .re-muted { color: ${COLORS.textMuted}; }
    .re-seats { position: relative; min-height: 0; display: grid; grid-template: repeat(3, 1fr) / repeat(3, 1fr); }
    .re-seats svg { position: absolute; inset: 0; width: 100%; height: 100%; overflow: visible; pointer-events: none; }
    .re-seat {
        position: relative;
        place-self: center;
        width: 76%;
        height: 72%;
        box-sizing: border-box;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        border: 1px solid ${COLORS.panelLine};
        border-radius: 1.2cqh;
        background: rgba(255, 255, 255, 0.04);
        line-height: 1.25;
    }
    .re-seat-winner { border-color: ${COLORS.accentOnDark}; }
    .re-seat-who, .re-seat-after { font-size: 2.6cqh; color: ${COLORS.textMuted}; }
    .re-seat-change { font-size: 4.4cqh; font-weight: 700; }
    .re-result-draw { grid-template-rows: 9.7cqh minmax(0, 1fr); }
    /*
     * 閉じる, as large as the playback buttons on the same screen: in the
     * bottom right corner of the result (where the seats leave room), and of
     * the round list (in view while the list scrolls; the list takes the
     * table's scale, so the button undoes it below 1).
     */
    .re-result-close { position: absolute; right: 4.3cqh; bottom: 3.2cqh; }
    .re-result-close .re-control { zoom: max(1, var(--table-scale, 1)); min-width: 52px; }
    .re-modal-footer { position: sticky; bottom: 0; display: flex; justify-content: flex-end; padding-top: 12px; background: ${COLORS.modalBackground}; }
    .re-modal-footer .re-control { zoom: max(1, calc(1 / var(--table-scale, 1))); min-width: 52px; }
    .re-result-draw .re-seats { grid-column: 1 / -1; justify-self: center; width: 70%; }

    .re-kyoku-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 14px;
        background-color: transparent !important;
        color: white !important;
    }
    .re-kyoku-table th, .re-kyoku-table td {
        border: 1px solid ${COLORS.tableBorder};
        padding: 8px;
        text-align: center;
        background-color: ${COLORS.tableHeaderBackground} !important;
        color: white !important;
    }
    .re-kyoku-table th {
        background-color: ${COLORS.tableHeaderBackground} !important;
        position: sticky;
        top: 0;
        color: white !important;
    }
    .re-kyoku-row:hover td {
        background-color: ${COLORS.highlightBoard} !important;
        cursor: pointer;
    }

    .limit-banner {
        width: fit-content;
        margin: 10px auto;
        padding: 5px 15px;
        border-radius: 4px;
        font-weight: bold;
        text-align: center;
        color: white;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    /*
     * Limit hands: white letters in a white edge, as what is only shown (the
     * turn's yellow is for what to press); yakuman larger.
     */
    .limit-mangan, .limit-haneman, .limit-baiman, .limit-sanbaiman, .limit-yakuman {
        border: 1px solid currentColor;
    }
    .limit-yakuman { 
        font-size: 1.4em;
        padding: 8px 20px;
        animation: shine 2s infinite;
    }
    @keyframes shine {
        0% { filter: brightness(1); }
        50% { filter: brightness(1.2); }
        100% { filter: brightness(1); }
    }

    /*
     * Parts over the view take the table's scale on the screen when the
     * renderer gives one (--table-scale, in a view it fits the table to);
     * otherwise they keep their size.
     */
    .re-modal-content, .debug-panel {
        zoom: var(--table-scale, 1);
    }

    /*
     * Playback buttons on the view: one panel in the bottom right corner,
     * beside the hand (the renderer keeps the table clear of it). The
     * panel has the look of the centre box on the table (dark see-through
     * face, thin light edge, shadow). Its buttons are all alike, a white
     * symbol over a white name on a light face with a thin edge, so that
     * each one's bounds show, and 8px apart against mistaken presses. Sized
     * by the table's scale, but never below 44px high, the size a finger can
     * press.
     */
    .re-playback-holder {
        position: absolute;
        right: 0;
        bottom: 0;
        z-index: 500;
    }
    .re-playback {
        zoom: max(1, var(--table-scale, 1));
        margin: 8px;
        padding: 8px;
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 8px;
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 12px;
        background: ${COLORS.centerInfoBackground};
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        -webkit-backdrop-filter: blur(8px);
        backdrop-filter: blur(8px);
    }
    .re-control {
        height: 44px;
        padding: 0 4px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 4px;
        border: 1px solid rgba(255, 255, 255, 0.22);
        border-radius: 8px;
        background: rgba(255, 255, 255, 0.08);
        color: #ffffff;
        font: 500 12px/1 ${FONT};
        white-space: nowrap;
        cursor: pointer;
    }
    .re-control svg {
        width: 20px;
        height: 20px;
        flex-shrink: 0;
        fill: currentColor;
    }
    .re-control:hover {
        background: rgba(255, 255, 255, 0.16);
    }
    .re-control:active {
        background: rgba(255, 255, 255, 0.26);
    }
    .re-control:focus-visible {
        outline: 2px solid var(--accent, #0e6a51);
        outline-offset: -2px;
    }
    /*
     * What to press on what is shown over the table (閉じる): filled with the
     * turn's yellow, the color of whose move it is, as the move there is the
     * viewer's. Nothing else there is yellow, so it stands apart from what is
     * only shown (the seats, the yaku, the limit) and from the other controls
     * (thin edges on a see-through face).
     */
    .re-control.re-primary {
        background: ${COLORS.turn};
        border-color: ${COLORS.turn};
        color: ${COLORS.turnInk};
        font-weight: 700;
    }
    .re-control.re-primary:hover {
        border-color: ${COLORS.turn};
        filter: brightness(1.08);
    }
    .re-control.re-primary:active {
        filter: brightness(0.92);
    }
    .re-control.re-primary:focus-visible {
        outline-color: #ffffff;
        outline-offset: 2px;
    }
    .re-playback .auto {
        grid-column: 1 / -1;
        flex-direction: row;
        gap: 8px;
    }
    .re-playback .auto .when-playing,
    .re-playback .auto.active-btn .when-stopped {
        display: none;
    }
    .re-playback .auto.active-btn .when-playing {
        display: block;
    }

    /*
     * The switch between the table in 2D and in 3D, in the top right corner
     * of the view: a control for each, side by side as in the playback panel,
     * the one in use filled with the turn's yellow as 閉じる is. Sized by the
     * table's scale, like the playback panel.
     */
    .re-renderer-switch {
        position: absolute;
        top: 0;
        right: 0;
        z-index: 500;
        zoom: max(1, var(--table-scale, 1));
        margin: 8px;
        display: flex;
        gap: 8px;
    }
    .re-renderer-switch .re-control {
        min-width: 44px;
        font-size: 13px;
    }
    .re-renderer-switch .re-control[aria-pressed="true"] {
        background: ${COLORS.turn};
        border-color: ${COLORS.turn};
        color: ${COLORS.turnInk};
        font-weight: 700;
    }

    /* 2D (Renderer2D.placeHand): the bottom seat's hand, apart from the board at the bottom of the view. */
    .re-hand-layer {
        position: absolute;
        left: 0;
        top: 0;
        width: 100%;
        height: 100%;
        z-index: 10;
        pointer-events: none;
        font-size: 14px;
        color: white;
        font-family: ${FONT};
    }
    .re-hand-layer > * {
        pointer-events: auto;
    }
    .re-hand-layer svg { width: 100%; height: 100%; display: block; }

    /* 3D (Renderer3D): the board only lays the tiles out; WebGL draws them. */
    .mahjong-board.board-webgl {
        visibility: hidden;
    }
    .board-webgl * {
        animation: none !important;
    }
`;

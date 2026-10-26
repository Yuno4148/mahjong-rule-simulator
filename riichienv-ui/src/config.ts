/**
 * Game and layout configuration for multi-variant viewer support.
 *
 * Centralizes all player-count-dependent constants so that
 * 4-player and 3-player (sanma) variants can share the same
 * rendering and game-state logic.
 */

export interface GameConfig {
    /** Number of players (4 for standard, 3 for sanma). */
    playerCount: number;
    /** Starting score for each player. */
    defaultScores: number[];
    /** MJAI wind identifiers per seat. */
    winds: string[];
    /** Sprite-sheet keys for wind kanji display. */
    windCharKeys: string[];
    /** Initial wall tile count at start of each kyoku. */
    initialWallRemaining: number;
    /**
     * GameRule JSON of the game, to score wins by its rule (four-player only).
     * Without it scores follow RiichiEnv (Tenhou values).
     */
    ruleJson?: string;
}

export interface LayoutConfig {
    /** Base board dimension in px (square). */
    boardSize: number;
    /** Rotation angles (degrees) for each player position relative to viewpoint. */
    playerAngles: number[];
    /** Overall content area width (the view area). */
    contentWidth: number;
    /** Overall content area height (the view area, then the row of controls). */
    contentHeight: number;
    /** View area dimension (board container). */
    viewAreaSize: number;
}

// ---------------------------------------------------------------------------
// 4-player (standard) presets
// ---------------------------------------------------------------------------

export function createGameConfig4P(): GameConfig {
    return {
        playerCount: 4,
        defaultScores: [25000, 25000, 25000, 25000],
        winds: ['東', '南', '西', '北'],
        windCharKeys: ['東_red', '南', '西', '北'],
        initialWallRemaining: 70,
    };
}

export function createLayoutConfig4P(): LayoutConfig {
    return {
        boardSize: 800,
        playerAngles: [0, -90, 180, 90],
        contentWidth: 880,
        contentHeight: 944,
        viewAreaSize: 880,
    };
}

// ---------------------------------------------------------------------------
// 3-player (sanma) presets
// ---------------------------------------------------------------------------

export function createGameConfig3P(): GameConfig {
    return {
        playerCount: 3,
        defaultScores: [35000, 35000, 35000],
        winds: ['東', '南', '西'],
        windCharKeys: ['東_red', '南', '西'],
        initialWallRemaining: 55,
    };
}

export function createLayoutConfig3P(): LayoutConfig {
    return {
        boardSize: 800,
        playerAngles: [0, -90, 180],
        contentWidth: 880,
        contentHeight: 944,
        viewAreaSize: 880,
    };
}

// ---------------------------------------------------------------------------
// Auto-detection of player count from log events
// ---------------------------------------------------------------------------

/**
 * Detect whether a log represents a 3-player or 4-player game.
 * Checks start_kyoku.tehais.length or start_game.names.length.
 * Falls back to 4 if detection fails.
 */
export function detectPlayerCount(
    events: { type: string; tehais?: any[]; names?: any[]; [key: string]: any }[],
): number {
    for (const e of events) {
        if (e.type === 'start_kyoku' && Array.isArray(e.tehais)) {
            return e.tehais.length;
        }
        if (e.type === 'start_game' && Array.isArray(e.names)) {
            return e.names.length;
        }
    }
    return 4;
}

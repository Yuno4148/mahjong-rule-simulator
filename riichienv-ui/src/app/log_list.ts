import type { SavedGame } from './game_store';
import { GAME_MODES, modeName } from './games';
import { PRESET_LABELS } from './rules';
import { signed } from './settlement';

/** 2026/10/28 14:05, in this browser's time zone. */
export function startedAt(iso: string): string {
    const d = new Date(iso);
    const two = (n: number) => String(n).padStart(2, '0');
    return `${d.getFullYear()}/${two(d.getMonth() + 1)}/${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}`;
}

/** A length's place from the shortest. */
const modeOrder = (mode: string) => GAME_MODES.length - GAME_MODES.findIndex(([value]) => value === mode);

/** A rule's place in order: the presets as the rule screen lists them, then saved rules by name. */
const ruleOrder = (name: string) => {
    const preset = Object.values(PRESET_LABELS).indexOf(name);
    return `${String(preset < 0 ? 999 : preset).padStart(3, '0')}${name}`;
};

/** The user's place, or null for a game that is not over (or saved without it). */
const rankOf = (game: SavedGame) => (game.done ? (game.rank ?? null) : null);

const rankCell = (g: SavedGame) => (!g.done ? '途中' : rankOf(g) !== null ? `${rankOf(g)}位` : '');

/**
 * A column of the list: its heading, its cell, the order of two games by it
 * (null: no value), and what a game is picked out by in it, if it can be.
 */
export interface Column {
    head: string;
    cell: (game: SavedGame) => string;
    key: (game: SavedGame) => string | number | null;
    group?: (game: SavedGame) => string;
}

export const COLUMNS: Column[] = [
    {
        head: '日時',
        cell: (g) => startedAt(g.started),
        key: (g) => g.started,
        group: (g) => startedAt(g.started).slice(0, 10),
    },
    { head: 'ルール', cell: (g) => g.ruleName, key: (g) => ruleOrder(g.ruleName), group: (g) => g.ruleName },
    { head: '長さ', cell: (g) => modeName(g.mode), key: (g) => modeOrder(g.mode), group: (g) => modeName(g.mode) },
    { head: '順位', cell: rankCell, key: rankOf, group: rankCell },
    { head: 'ポイント', cell: (g) => (g.points != null ? signed(g.points) : ''), key: (g) => g.points ?? null },
];

/** The column the list is in the order of, and which way. */
export interface ListOrder {
    column: number;
    ascending: boolean;
}

/** Two keys that are both there, in order. */
function compareKeys(a: string | number, b: string | number): number {
    return typeof a === 'number' && typeof b === 'number' ? a - b : String(a).localeCompare(String(b), 'ja');
}

/** Two keys in order, `way` (1 or -1) round; a missing key (null) comes last either way. */
function compareOrMissing(x: string | number | null, y: string | number | null, way: number): number {
    if (x === null || y === null) return x === y ? 0 : x === null ? 1 : -1;
    return way * compareKeys(x, y);
}

/** The games in the order of a column; ties the latest first. */
export function sortGames(games: SavedGame[], { column, ascending }: ListOrder): SavedGame[] {
    const key = COLUMNS[column].key;
    return [...games].sort(
        (a, b) => compareOrMissing(key(a), key(b), ascending ? 1 : -1) || b.started.localeCompare(a.started),
    );
}

/** Whether a game is among those picked out: each column's pick (null: any) is its value there. */
export function isPicked(game: SavedGame, picked: (string | null)[]): boolean {
    return COLUMNS.every((c, i) => picked[i] === null || c.group?.(game) === picked[i]);
}

/** The values a column can pick games out by, in its order (days: the latest first). */
export function choices(games: SavedGame[], column: number): string[] {
    const { group, key } = COLUMNS[column];
    if (!group) return [];
    const first = new Map<string, SavedGame>();
    for (const game of games) {
        const value = group(game);
        if (value && !first.has(value)) first.set(value, game);
    }
    const way = column === 0 ? -1 : 1;
    return [...first.entries()].sort(([, a], [, b]) => compareOrMissing(key(a), key(b), way)).map(([value]) => value);
}

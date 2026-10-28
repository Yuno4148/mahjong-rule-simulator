/**
 * The games played in this browser (IndexedDB), each saved as it is played,
 * finished or not, so that it can be looked back on (docs/design.md section 8.3).
 */
export interface SavedGame {
    /** When the game started (ISO 8601); the key of the game. */
    started: string;
    ruleName: string;
    /** The rule as GameRule JSON. */
    rule: string;
    /** One of GAME_MODES. */
    mode: string;
    seat: number;
    seed: number;
    /** The whole log, one MJAI event a line. */
    log: string[];
    done: boolean;
    /** The user's place and points once the game is over; null before. */
    rank: number | null;
    points: number | null;
}

const DB_NAME = 'mahjong-rule-simulator';
const STORE = 'games';

function openDb(): Promise<IDBDatabase> {
    return new Promise((resolve, reject) => {
        const request = indexedDB.open(DB_NAME, 1);
        request.onupgradeneeded = () => request.result.createObjectStore(STORE, { keyPath: 'started' });
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
    });
}

/** The saved games, the latest first. */
export async function listGames(): Promise<SavedGame[]> {
    const db = await openDb();
    try {
        const games = await new Promise<SavedGame[]>((resolve, reject) => {
            const request = db.transaction(STORE).objectStore(STORE).getAll();
            request.onsuccess = () => resolve(request.result);
            request.onerror = () => reject(request.error);
        });
        return games.sort((a, b) => b.started.localeCompare(a.started));
    } finally {
        db.close();
    }
}

/** Save `game`, in place of what was saved of it before. */
export async function saveGame(game: SavedGame): Promise<void> {
    const db = await openDb();
    try {
        await new Promise<void>((resolve, reject) => {
            const tx = db.transaction(STORE, 'readwrite');
            tx.objectStore(STORE).put(game);
            tx.oncomplete = () => resolve();
            tx.onerror = () => reject(tx.error);
        });
    } finally {
        db.close();
    }
}

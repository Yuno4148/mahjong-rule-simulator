import { describe, expect, it } from 'vitest';
import { PUBLISHED_LOGS, publishedGames, type SavedGame } from '../app/game_store';

const aiGame: SavedGame = {
    started: '2026-12-09T02:55:00.000Z',
    ruleName: '天鳳',
    rule: '{}',
    mode: '4p-half',
    seat: 2,
    seed: 7,
    log: ['{"type":"start_game"}'],
    done: true,
    rank: 1,
    points: 49.7,
};

/** A fetch that answers `url` with `status` and `body`, and throws for any other address. */
function fakeFetch(url: string, status: number, body: unknown): typeof fetch {
    return (async (input: RequestInfo | URL) => {
        if (String(input) !== url) throw new TypeError('network error');
        return new Response(JSON.stringify(body), { status });
    }) as typeof fetch;
}

describe('publishedGames', () => {
    it('reads the games put next to the page', async () => {
        expect(await publishedGames(PUBLISHED_LOGS, fakeFetch(PUBLISHED_LOGS, 200, [aiGame]))).toEqual([aiGame]);
    });

    it('has none when the page has no such file', async () => {
        expect(await publishedGames(PUBLISHED_LOGS, fakeFetch(PUBLISHED_LOGS, 404, 'not found'))).toEqual([]);
    });

    it('has none when the file cannot be read', async () => {
        expect(await publishedGames('elsewhere.json', fakeFetch(PUBLISHED_LOGS, 200, [aiGame]))).toEqual([]);
    });
});

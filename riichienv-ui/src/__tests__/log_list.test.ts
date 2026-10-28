import { describe, expect, it } from 'vitest';
import type { SavedGame } from '../app/game_store';
import { COLUMNS, choices, isPicked, sortGames, startedAt } from '../app/log_list';

// Started at a local time, so that the day and the time read as written here.
function game(
    when: [number, number, number, number],
    ruleName: string,
    mode: string,
    rank: number | null,
    points: number | null,
): SavedGame {
    const [month, day, hour, minute] = when;
    return {
        started: new Date(2026, month - 1, day, hour, minute).toISOString(),
        ruleName,
        rule: '{}',
        mode,
        seat: 0,
        seed: 1,
        log: [],
        done: rank !== null,
        rank,
        points,
    };
}

const unfinished = game([10, 28, 14, 5], '連盟公式', '4p-half', null, null);
const fourth = game([10, 28, 13, 10], '連盟公式', '4p-half', 4, -12.1);
const second = game([10, 28, 11, 40], '最高位戦', '4p-east', 2, -11);
const first = game([10, 27, 22, 15], '協会', '4p-half', 1, 49.4);
const firstShort = game([10, 27, 21, 30], 'WRC', '4p-east', 1, 18);
const saved = game([10, 27, 20, 5], '自分のルール', '4p-single', 2, -4);
const games = [first, saved, unfinished, second, fourth, firstShort];

const cells = (list: SavedGame[], column: number) => list.map((g) => COLUMNS[column].cell(g));

describe('startedAt', () => {
    it('reads the day and the minute in this time zone', () => {
        expect(startedAt(fourth.started)).toBe('2026/10/28 13:10');
    });
});

describe('sortGames', () => {
    it('puts the latest first by default', () => {
        expect(sortGames(games, { column: 0, ascending: false })).toEqual([
            unfinished,
            fourth,
            second,
            first,
            firstShort,
            saved,
        ]);
    });

    it('puts the games without points last either way round', () => {
        expect(cells(sortGames(games, { column: 4, ascending: true }), 4)).toEqual([
            '-12.1',
            '-11.0',
            '-4.0',
            '+18.0',
            '+49.4',
            '',
        ]);
        expect(cells(sortGames(games, { column: 4, ascending: false }), 4)).toEqual([
            '+49.4',
            '+18.0',
            '-4.0',
            '-11.0',
            '-12.1',
            '',
        ]);
    });

    it('orders places with ties the latest first, and unfinished games last', () => {
        expect(sortGames(games, { column: 3, ascending: true })).toEqual([
            first,
            firstShort,
            second,
            saved,
            fourth,
            unfinished,
        ]);
    });

    it('orders lengths from the shortest and rules as the rule screen lists them', () => {
        expect(cells(sortGames(games, { column: 2, ascending: true }), 2)).toEqual([
            '1局',
            '東風戦',
            '東風戦',
            '半荘戦',
            '半荘戦',
            '半荘戦',
        ]);
        expect(cells(sortGames(games, { column: 1, ascending: true }), 1)).toEqual([
            '連盟公式',
            '連盟公式',
            '最高位戦',
            '協会',
            'WRC',
            '自分のルール',
        ]);
    });
});

describe('isPicked', () => {
    it('keeps the games that have every picked value', () => {
        const picked = [null, '連盟公式', null, '途中', null];
        expect(games.filter((g) => isPicked(g, picked))).toEqual([unfinished]);
        expect(games.filter((g) => isPicked(g, [null, null, null, null, null]))).toEqual(games);
        expect(games.filter((g) => isPicked(g, ['2026/10/27', null, null, null, null]))).toEqual([
            first,
            saved,
            firstShort,
        ]);
    });
});

describe('choices', () => {
    it('offers the values there are, in each column order', () => {
        expect(choices(games, 0)).toEqual(['2026/10/28', '2026/10/27']);
        expect(choices(games, 1)).toEqual(['連盟公式', '最高位戦', '協会', 'WRC', '自分のルール']);
        expect(choices(games, 2)).toEqual(['1局', '東風戦', '半荘戦']);
        expect(choices(games, 3)).toEqual(['1位', '2位', '4位', '途中']);
        expect(choices(games, 4)).toEqual([]);
    });
});

import { describe, expect, it } from 'vitest';
import { type Settlement, settlementRows, signed } from '../app/settlement';

// The engine's ranks and points for these scores under the Renmei preset
// (return 30,000; floating rank points), seats East, South, West, North.
function renmei(scores: number[], ranks: number[], points: number[]): Settlement {
    return { heading: '連盟公式・半荘戦', scores, ranks, points, returnScore: 30000, human: 0 };
}

const cells = (s: Settlement) =>
    settlementRows(s).map((r) => [r.seat, r.rank, r.score, r.base, r.rankPoints, r.points]);

describe('settlementRows', () => {
    it('lists the seats from first to last place with the score, its part, the rank points and the points', () => {
        // Two seats at or above the starting score: rank points +8 / +4 / -4 / -8.
        const s = renmei([33800, 46200, 15500, 24500], [2, 1, 4, 3], [7.8, 24.2, -22.5, -9.5]);
        expect(cells(s)).toEqual([
            [1, '1位', '46,200', '+16.2', '+8.0', '+24.2'],
            [0, '2位', '33,800', '+3.8', '+4.0', '+7.8'],
            [3, '3位', '24,500', '-5.5', '-4.0', '-9.5'],
            [2, '4位', '15,500', '-14.5', '-8.0', '-22.5'],
        ]);
    });

    it('keeps tied seats in seat order with the same place and the shared rank points', () => {
        // East and North tie for second and split -1 and -3.
        const s = renmei([27000, 46200, 19800, 27000], [2, 1, 4, 2], [-5, 28.2, -18.2, -5]);
        expect(cells(s)).toEqual([
            [1, '1位', '46,200', '+16.2', '+12.0', '+28.2'],
            [0, '2位', '27,000', '-3.0', '-2.0', '-5.0'],
            [3, '2位', '27,000', '-3.0', '-2.0', '-5.0'],
            [2, '4位', '19,800', '-10.2', '-8.0', '-18.2'],
        ]);
    });
});

describe('signed', () => {
    it('shows the sign and one decimal, with no sign for zero', () => {
        expect(signed(11.2)).toBe('+11.2');
        expect(signed(-8.8)).toBe('-8.8');
        expect(signed(0)).toBe('0.0');
    });

    it('rounds away the error of adding decimals', () => {
        expect(signed(7.8 - 3.8)).toBe('+4.0');
        expect(signed(-1e-15)).toBe('0.0');
    });
});

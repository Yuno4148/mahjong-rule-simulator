/** A game settled under its rule (the engine's scores, ranks and points). */
export interface Settlement {
    /** The rule's name and the length of the game. */
    heading: string;
    /** By seat, as the engine gives them. */
    scores: ArrayLike<number>;
    ranks: ArrayLike<number>;
    points: ArrayLike<number>;
    returnScore: number;
    /** The user's seat. */
    human: number;
}

/** A row of the settlement, as shown. */
export interface SettlementRow {
    seat: number;
    rank: string;
    score: string;
    /** The part of the points from the score (素点): (score - return score) / 1,000. */
    base: string;
    /** The rank points (順位点): the points less the part from the score. */
    rankPoints: string;
    points: string;
}

/** A number of points with its sign and one decimal (+11.2, 0.0, -8.8). */
export function signed(value: number): string {
    const v = Math.round(value * 10) / 10 || 0;
    return `${v > 0 ? '+' : ''}${v.toFixed(1)}`;
}

/** The rows from first to last place; tied seats in seat order, as the engine places them. */
export function settlementRows(s: Settlement): SettlementRow[] {
    return [0, 1, 2, 3]
        .sort((a, b) => s.ranks[a] - s.ranks[b] || s.scores[b] - s.scores[a] || a - b)
        .map((seat) => {
            const base = (s.scores[seat] - s.returnScore) / 1000;
            return {
                seat,
                rank: `${s.ranks[seat]}位`,
                score: s.scores[seat].toLocaleString('ja-JP'),
                base: signed(base),
                rankPoints: signed(s.points[seat] - base),
                points: signed(s.points[seat]),
            };
        });
}

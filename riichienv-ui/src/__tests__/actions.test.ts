import { describe, expect, it } from 'vitest';
import { buttonActions, discardFor, type LegalAction, randomAction } from '../app/actions';

function discard(tile: number, pai: string, tsumogiri: boolean): LegalAction {
    return {
        action: { action_type: 'Discard', tile, consume_tiles: [], actor: 0 },
        mjai: { type: 'dahai', actor: 0, pai, tsumogiri },
    };
}

describe('discardFor', () => {
    // 5m in the hand (id 17) and a drawn 5m (id 18).
    const legal = [discard(17, '5m', false), discard(18, '5m', true), discard(0, '1m', false)];

    it('discards the drawn tile as tsumogiri from the last place of the hand', () => {
        expect(discardFor(legal, '5m', true)?.action.tile).toBe(18);
    });

    it('discards the same tile from the hand otherwise', () => {
        expect(discardFor(legal, '5m', false)?.action.tile).toBe(17);
        expect(discardFor(legal, '1m', true)?.action.tile).toBe(0);
    });

    it('finds nothing for a tile that cannot be discarded', () => {
        expect(discardFor(legal, '9p', false)).toBeUndefined();
        expect(discardFor([], '5m', true)).toBeUndefined();
    });
});

describe('randomAction', () => {
    it('chooses one of the legal actions', () => {
        const legal = [discard(17, '5m', false), discard(0, '1m', false)];
        for (let i = 0; i < 20; i++) expect(legal).toContain(randomAction(legal));
    });
});

describe('buttonActions', () => {
    function chi(consumeTiles: number[], consumed: string[]): LegalAction {
        return {
            action: { action_type: 'Chi', tile: 4, consume_tiles: consumeTiles, actor: 0 },
            mjai: { type: 'chi', actor: 0, target: 3, pai: '2m', consumed },
        };
    }

    it('drops discards and calls that look the same', () => {
        // Two 3m copies (8, 9) make the same chi; 1m3m is another chi.
        const pass: LegalAction = {
            action: { action_type: 'Pass', tile: null, consume_tiles: [], actor: 0 },
            mjai: { type: 'none' },
        };
        const legal = [
            discard(17, '5m', false),
            chi([8, 12], ['3m', '4m']),
            chi([9, 12], ['3m', '4m']),
            chi([0, 8], ['1m', '3m']),
            pass,
        ];
        expect(buttonActions(legal)).toEqual([legal[1], legal[3], pass]);
    });
});

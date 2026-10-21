import type { MjaiEvent } from '../types';

/** A legal action from `Game.observe`: the engine's action and its MJAI message. */
export interface LegalAction {
    action: { action_type: string; tile: number | null; consume_tiles: number[]; actor: number | null };
    mjai: MjaiEvent;
}

export const ACTION_LABELS: Record<string, string> = {
    Chi: 'チー',
    Pon: 'ポン',
    Daiminkan: 'カン',
    Ankan: '暗槓',
    Kakan: '加槓',
    Riichi: 'リーチ',
    Tsumo: 'ツモ',
    Ron: 'ロン',
    KyushuKyuhai: '九種九牌',
    Pass: '見送り',
};

/**
 * The discard for a click on the hand tile `tile`. `isLast`: the tile is the
 * last one of the hand, where a drawn tile sits; it is discarded as tsumogiri.
 */
export function discardFor(legal: LegalAction[], tile: string, isLast: boolean): LegalAction | undefined {
    const same = legal.filter((a) => a.action.action_type === 'Discard' && a.mjai.pai === tile);
    return same.find((a) => !!a.mjai.tsumogiri === isLast) ?? same[0];
}

/** The default opponent of RiichiEnv: one of the legal actions at random. */
export function randomAction(legal: LegalAction[]): LegalAction {
    return legal[Math.floor(Math.random() * legal.length)];
}

/**
 * The actions other than discards, one per look: calls that use tiles of the
 * same kinds (different copies of a tile) are the same choice for the player.
 */
export function buttonActions(legal: LegalAction[]): LegalAction[] {
    const seen = new Set<string>();
    return legal.filter((a) => {
        if (a.action.action_type === 'Discard') return false;
        const key = JSON.stringify([a.action.action_type, a.mjai.pai, a.mjai.consumed]);
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
    });
}

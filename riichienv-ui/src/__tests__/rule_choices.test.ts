import { beforeAll, describe, expect, it, vi } from 'vitest';

vi.mock('../wasm/loader', () => ({
    getWasm: () => ({
        rule_preset_names: () => ['renmei', 'tenhou'],
        rule_preset: (name: string) => JSON.stringify({ name }),
    }),
}));

import { ruleChoice, ruleChoices } from '../app/rule_editor';

beforeAll(() => {
    // A rule saved in this browser (the key of rule_editor's storage).
    const store: Record<string, string> = {
        'mahjong-rule-simulator/rules': JSON.stringify({ mine: { name: 'mine' } }),
    };
    vi.stubGlobal('localStorage', { getItem: (k: string) => store[k] ?? null });
});

describe('rule choices', () => {
    it('list the presets and then the saved rules', () => {
        const groups = ruleChoices();
        expect(groups.map((g) => g.label)).toEqual(['プリセット', '保存したルール']);
        expect(ruleChoice('saved:mine')).toBeDefined();
    });

    it('list the presets alone with presetsOnly, even when rules are saved', () => {
        const groups = ruleChoices(true);
        expect(groups.map((g) => g.label)).toEqual(['プリセット']);
        expect(groups[0].rules.map((r) => r.key)).toEqual(['preset:renmei', 'preset:tenhou']);
        expect(ruleChoice('saved:mine', true)).toBeUndefined();
        expect(ruleChoice('preset:tenhou', true)).toBeDefined();
    });
});

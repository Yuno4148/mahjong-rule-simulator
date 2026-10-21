import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import { PRESET_LABELS, RULE_ITEMS, ruleKeys, UNLISTED_KEYS } from '../app/rules';
// Built by `npm run build:wasm`.
import * as wasm from '../wasm/pkg/riichienv_wasm';

beforeAll(() => {
    wasm.initSync({ module: readFileSync(new URL('../wasm/pkg/riichienv_wasm_bg.wasm', import.meta.url)) });
});

describe('rule items', () => {
    it('edit every GameRule item of the 30 items once', () => {
        const keys = Object.keys(JSON.parse(wasm.rule_preset('tenhou')));
        expect([...ruleKeys(), ...UNLISTED_KEYS].sort()).toEqual([...keys].sort());
    });

    it('have a label for every preset and every preset value', () => {
        for (const name of wasm.rule_preset_names()) {
            expect(PRESET_LABELS[name]).toBeDefined();
            const rule = JSON.parse(wasm.rule_preset(name));
            for (const item of RULE_ITEMS) {
                for (const field of item.fields) {
                    if (field.kind === 'select') {
                        expect(field.options.map(([v]) => v)).toContain(rule[field.key]);
                    }
                }
            }
        }
    });
});

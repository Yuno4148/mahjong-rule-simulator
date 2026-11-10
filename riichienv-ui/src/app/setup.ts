import { el } from './dom';
import { GAME_MODES, SEATS } from './games';
import type { GameSettings } from './practice';
import { fillRuleSelect, ruleChoice } from './rule_editor';

/**
 * The game preparation (docs/design.md section 8.3): the rule (the presets
 * only; saved rules are not offered), the length of the game, the user's seat
 * and the wall's number; 対局を始める starts the game with them (onStart).
 */
export class SetupScreen {
    onStart: ((settings: GameSettings) => void) | null = null;

    private ruleSelect = el('select');
    private modeSelect = el('select');
    private seatSelect = el('select');
    private seedInput = el('input');

    constructor(root: HTMLElement) {
        root.replaceChildren();
        for (const [value, label] of GAME_MODES) {
            const opt = el('option', label);
            opt.value = value;
            this.modeSelect.append(opt);
        }
        SEATS.forEach((label, seat) => {
            const opt = el('option', label);
            opt.value = String(seat);
            this.seatSelect.append(opt);
        });
        this.seedInput.type = 'number';
        this.seedInput.min = '0';
        this.seedInput.placeholder = 'ランダム';
        const start = el('button', '対局を始める');
        start.className = 'primary';
        start.onclick = () => this.start();

        const form = el('div');
        form.className = 'setup';
        for (const [label, control] of [
            ['ルール', this.ruleSelect],
            ['対局の長さ', this.modeSelect],
            ['自分の席', this.seatSelect],
            ['牌山の番号', this.seedInput],
        ] as const) {
            form.append(el('label', label), control);
        }
        form.append(start);
        root.append(form);
        this.refresh();
    }

    /** The presets to choose from again. Rules saved in this browser are not offered here. */
    refresh() {
        fillRuleSelect(this.ruleSelect, this.ruleSelect.value || 'preset:renmei', true);
        if (!this.ruleSelect.value) this.ruleSelect.value = 'preset:renmei';
    }

    private start() {
        const rule = ruleChoice(this.ruleSelect.value, true);
        if (!rule) return;
        this.onStart?.({
            ruleJson: rule.json(),
            ruleName: rule.label,
            mode: this.modeSelect.value,
            seat: Number(this.seatSelect.value),
            seed: this.seedInput.value === '' ? null : Number(this.seedInput.value),
        });
    }
}

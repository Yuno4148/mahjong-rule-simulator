import { getWasm } from '../wasm/loader';
import { downloadText, el } from './dom';
import { type Field, PRESET_LABELS, RULE_ITEMS, type Rule } from './rules';

const STORAGE_KEY = 'mahjong-rule-simulator/rules';

/** Rules the user saved in this browser, by name. */
function loadSaved(): Record<string, Rule> {
    try {
        return JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}');
    } catch {
        return {};
    }
}

function storeSaved(rules: Record<string, Rule>): boolean {
    try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(rules));
        return true;
    } catch {
        return false;
    }
}

/**
 * The rule settings screen: the 30 items as on/off, choices and numbers,
 * the presets, rules saved in the browser, and JSON export and import.
 * The engine checks every change (`rule_normalize`); `onChange` tells the
 * other screens about the rule.
 */
export class RuleEditor {
    /** The rule in the form, as GameRule JSON. */
    rule: Rule = {};
    /** Name of the preset or saved rule the form started from. */
    name = '';
    modified = false;
    /** Why the engine cannot use the rule, or null. */
    error: string | null = null;
    onChange: (() => void) | null = null;

    private source: HTMLSelectElement;
    private status: HTMLElement;
    private form: HTMLElement;
    private fillers: (() => void)[] = [];

    constructor(root: HTMLElement) {
        root.replaceChildren();

        const bar = el('div');
        bar.className = 'toolbar';
        this.source = el('select');
        this.source.onchange = () => this.loadSource(this.source.value);
        const nameInput = el('input');
        nameInput.placeholder = '保存する名前';
        const saveBtn = el('button', '名前を付けて保存');
        saveBtn.onclick = () => this.save(nameInput.value.trim());
        const deleteBtn = el('button', '保存したルールを削除');
        deleteBtn.onclick = () => this.deleteSaved();
        const exportBtn = el('button', 'JSON に書き出す');
        exportBtn.onclick = () => this.exportJson();
        const importInput = el('input');
        importInput.type = 'file';
        importInput.accept = '.json,application/json';
        importInput.hidden = true;
        importInput.onchange = () => {
            const file = importInput.files?.[0];
            if (file) file.text().then((text) => this.setRule(text, file.name.replace(/\.json$/i, '')));
            importInput.value = '';
        };
        const importBtn = el('button', 'JSON を読み込む');
        importBtn.onclick = () => importInput.click();
        bar.append(
            el('label', 'ルール'),
            this.source,
            nameInput,
            saveBtn,
            deleteBtn,
            exportBtn,
            importBtn,
            importInput,
        );

        this.status = el('div');
        this.status.className = 'rule-status';
        this.form = el('div');
        this.form.className = 'rule-form';
        for (const item of RULE_ITEMS) this.form.append(this.renderItem(item.no, item.title, item.fields));

        root.append(bar, this.status, this.form);
        this.refreshSources('preset:renmei');
        this.loadSource('preset:renmei');
    }

    /** The rule as JSON for the engine, or null when it cannot be used. */
    ruleJson(): string | null {
        return this.error ? null : JSON.stringify(this.rule);
    }

    displayName(): string {
        return this.modified ? `${this.name}（変更あり）` : this.name;
    }

    private refreshSources(selected: string) {
        this.source.replaceChildren();
        const presets = el('optgroup');
        presets.label = 'プリセット';
        for (const name of getWasm()!.rule_preset_names()) {
            const opt = el('option', PRESET_LABELS[name] ?? name);
            opt.value = `preset:${name}`;
            presets.append(opt);
        }
        this.source.append(presets);
        const saved = Object.keys(loadSaved());
        if (saved.length > 0) {
            const group = el('optgroup');
            group.label = '保存したルール';
            for (const name of saved) {
                const opt = el('option', name);
                opt.value = `saved:${name}`;
                group.append(opt);
            }
            this.source.append(group);
        }
        this.source.value = selected;
    }

    private loadSource(value: string) {
        const [kind, name] = [value.slice(0, value.indexOf(':')), value.slice(value.indexOf(':') + 1)];
        if (kind === 'preset') {
            this.setRule(getWasm()!.rule_preset(name), PRESET_LABELS[name] ?? name);
        } else {
            const rule = loadSaved()[name];
            if (rule) this.setRule(JSON.stringify(rule), name);
        }
    }

    /** Load GameRule JSON into the form. Returns false when the engine rejects it. */
    private setRule(json: string, name: string): boolean {
        let normalized: string;
        try {
            normalized = getWasm()!.rule_normalize(json);
        } catch (e) {
            this.showMessage(`読み込めませんでした：${e}`, true);
            return false;
        }
        this.rule = JSON.parse(normalized);
        this.name = name;
        this.modified = false;
        this.error = null;
        for (const fill of this.fillers) fill();
        this.changed(false);
        return true;
    }

    private changed(edited: boolean) {
        if (edited) {
            this.modified = true;
            try {
                getWasm()!.rule_normalize(JSON.stringify(this.rule));
                this.error = null;
            } catch (e) {
                this.error = String(e);
            }
        }
        this.showMessage(this.error ? `このルールは使えません：${this.error}` : '', !!this.error);
        this.onChange?.();
    }

    private showMessage(text: string, isError: boolean) {
        this.status.textContent = text;
        this.status.classList.toggle('error', isError);
    }

    private save(name: string) {
        if (!name) {
            this.showMessage('名前がありません', true);
            return;
        }
        if (this.error) {
            this.showMessage(`使えないルールは保存できません：${this.error}`, true);
            return;
        }
        const saved = loadSaved();
        if (saved[name] && !window.confirm(`「${name}」を上書きしますか`)) return;
        saved[name] = this.rule;
        if (!storeSaved(saved)) {
            this.showMessage('ブラウザに保存できませんでした', true);
            return;
        }
        this.refreshSources(`saved:${name}`);
        this.name = name;
        this.modified = false;
        this.changed(false);
    }

    private deleteSaved() {
        const value = this.source.value;
        if (!value.startsWith('saved:')) {
            this.showMessage('プリセットは削除できません', true);
            return;
        }
        const name = value.slice('saved:'.length);
        if (!window.confirm(`「${name}」を削除しますか`)) return;
        const saved = loadSaved();
        delete saved[name];
        storeSaved(saved);
        this.refreshSources('preset:renmei');
        this.loadSource('preset:renmei');
    }

    private exportJson() {
        if (this.error) {
            this.showMessage(`使えないルールは書き出せません：${this.error}`, true);
            return;
        }
        downloadText(`${this.name}.json`, getWasm()!.rule_normalize(JSON.stringify(this.rule)), 'application/json');
    }

    private renderItem(no: string, title: string, fields: Field[]): HTMLElement {
        const row = el('div');
        row.className = 'rule-item';
        const head = el('div');
        head.className = 'rule-title';
        if (no) {
            const num = el('span', no);
            num.className = 'rule-no';
            head.append(num);
        }
        head.append(title);
        const body = el('div');
        body.className = 'rule-fields';
        // A lone on/off item is a switch; several on/off items are chips.
        const alone = fields.length === 1;
        for (const field of fields) body.append(this.renderField(field, alone));
        row.append(head, body);
        return row;
    }

    private renderField(field: Field, alone: boolean): HTMLElement {
        if (field.kind === 'uma') return this.renderUma();
        if (field.kind === 'toggle') {
            return alone ? this.switchControl(field.key, field.label) : this.chip(field.key, field.label);
        }
        if (field.kind === 'select') {
            const control = this.segmented(
                field.options,
                () => this.rule[field.key],
                (v) => (this.rule[field.key] = v),
            );
            if (!field.label) return control;
            const wrap = el('div');
            wrap.className = 'rule-field';
            const label = el('span', field.label);
            label.className = 'field-label';
            wrap.append(label, control);
            return wrap;
        }
        const wrap = el('label');
        wrap.className = 'rule-field';
        const input = this.numberInput(
            () => this.rule[field.key],
            (v) => (this.rule[field.key] = v),
        );
        input.step = String(field.step);
        if (field.min !== undefined) input.min = String(field.min);
        if (field.label) {
            const label = el('span', field.label);
            label.className = 'field-label';
            wrap.append(label);
        }
        wrap.append(input);
        return wrap;
    }

    private switchControl(key: string, text: string): HTMLElement {
        const wrap = el('label');
        wrap.className = 'switch';
        const box = el('input');
        box.type = 'checkbox';
        box.onchange = () => {
            this.rule[key] = box.checked;
            this.changed(true);
        };
        this.fillers.push(() => (box.checked = !!this.rule[key]));
        const track = el('span');
        track.className = 'track';
        wrap.append(box, track, text);
        return wrap;
    }

    private chip(key: string, text: string): HTMLElement {
        const button = el('button', text);
        button.type = 'button';
        button.className = 'chip';
        button.onclick = () => {
            this.rule[key] = !this.rule[key];
            button.setAttribute('aria-pressed', String(this.rule[key]));
            this.changed(true);
        };
        this.fillers.push(() => button.setAttribute('aria-pressed', String(!!this.rule[key])));
        return button;
    }

    private segmented<T>(options: [T, string][], get: () => T, set: (v: T) => void): HTMLElement {
        const group = el('div');
        group.className = 'segmented';
        const buttons = options.map(([value, label]) => {
            const button = el('button', label);
            button.type = 'button';
            button.onclick = () => {
                set(value);
                fill();
                this.changed(true);
            };
            return button;
        });
        const fill = () => buttons.forEach((b, i) => b.setAttribute('aria-pressed', String(options[i][0] === get())));
        this.fillers.push(fill);
        group.append(...buttons);
        return group;
    }

    private numberInput(get: () => number, set: (v: number) => void): HTMLInputElement {
        const input = el('input');
        input.type = 'number';
        input.oninput = () => {
            set(input.value === '' ? Number.NaN : Number(input.value));
            this.changed(true);
        };
        this.fillers.push(() => (input.value = String(get())));
        return input;
    }

    /** Item 2: fixed rank points, or rank points by the number of floating players. */
    private renderUma(): HTMLElement {
        const wrap = el('div');
        wrap.className = 'uma';
        const mode = this.segmented<boolean>(
            [
                [false, '固定'],
                [true, '浮き沈み'],
            ],
            () => this.rule.floating_uma != null,
            // Start the floating table from the fixed rank points.
            (floating) => {
                this.rule.floating_uma = floating ? Array.from({ length: 5 }, () => [...this.rule.uma]) : null;
                for (const fill of this.fillers) fill();
            },
        );
        const fixed = this.umaTable([
            { label: '', get: (rank) => this.rule.uma[rank], set: (rank, v) => (this.rule.uma[rank] = v) },
        ]);
        const floating = this.umaTable(
            [0, 1, 2, 3, 4].map((floaters) => ({
                label: `浮き${floaters}人`,
                get: (rank: number) => this.rule.floating_uma?.[floaters][rank] ?? 0,
                set: (rank: number, v: number) => (this.rule.floating_uma[floaters][rank] = v),
            })),
        );
        const show = () => {
            const isFloating = this.rule.floating_uma != null;
            fixed.hidden = isFloating;
            floating.hidden = !isFloating;
        };
        this.fillers.push(show);
        wrap.append(mode, fixed, floating);
        return wrap;
    }

    /** Rank points as a table: the ranks as its header, then a row of inputs per entry. */
    private umaTable(
        rows: { label: string; get: (rank: number) => number; set: (rank: number, v: number) => void }[],
    ): HTMLElement {
        const table = el('div');
        table.className = 'uma-table';
        table.append(el('span'), ...[1, 2, 3, 4].map((rank) => el('span', `${rank}位`)));
        for (const row of rows) {
            table.append(el('span', row.label));
            for (let rank = 0; rank < 4; rank++) {
                table.append(
                    this.numberInput(
                        () => row.get(rank),
                        (v) => row.set(rank, v),
                    ),
                );
            }
        }
        return table;
    }
}

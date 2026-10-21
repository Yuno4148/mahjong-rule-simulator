import { getWasm } from '../wasm/loader';
import { downloadText } from './download';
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

function el<K extends keyof HTMLElementTagNameMap>(tag: K, text?: string): HTMLElementTagNameMap[K] {
    const e = document.createElement(tag);
    if (text !== undefined) e.textContent = text;
    return e;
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
        if (this.error) {
            this.showMessage(`このルールは使えません：${this.error}`, true);
        } else {
            this.showMessage(`練習で使うルール：${this.displayName()}`, false);
        }
        this.onChange?.();
    }

    private showMessage(text: string, isError: boolean) {
        this.status.textContent = text;
        this.status.classList.toggle('error', isError);
    }

    private save(name: string) {
        if (!name) {
            this.showMessage('保存する名前を入れてください', true);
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
        const head = el('div', no ? `${no}. ${title}` : title);
        head.className = 'rule-title';
        const body = el('div');
        body.className = 'rule-fields';
        for (const field of fields) body.append(this.renderField(field));
        row.append(head, body);
        return row;
    }

    private renderField(field: Field): HTMLElement {
        if (field.kind === 'uma') return this.renderUma();
        const wrap = el('label');
        wrap.className = 'rule-field';
        if (field.kind === 'toggle') {
            const box = el('input');
            box.type = 'checkbox';
            box.onchange = () => {
                this.rule[field.key] = box.checked;
                this.changed(true);
            };
            this.fillers.push(() => (box.checked = !!this.rule[field.key]));
            wrap.append(box, field.label);
        } else if (field.kind === 'select') {
            const select = el('select');
            field.options.forEach(([, label], i) => {
                const opt = el('option', label);
                opt.value = String(i);
                select.append(opt);
            });
            select.onchange = () => {
                this.rule[field.key] = field.options[Number(select.value)][0];
                this.changed(true);
            };
            this.fillers.push(() => {
                select.value = String(field.options.findIndex(([v]) => v === this.rule[field.key]));
            });
            if (field.label) wrap.append(`${field.label} `);
            wrap.append(select);
        } else {
            const input = this.numberInput(
                () => this.rule[field.key],
                (v) => (this.rule[field.key] = v),
            );
            input.step = String(field.step);
            if (field.min !== undefined) input.min = String(field.min);
            wrap.append(`${field.label} `, input);
        }
        return wrap;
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
        const mode = el('select');
        for (const [value, label] of [
            ['fixed', '固定'],
            ['floating', '浮き沈み（持ち点以上の人数ごと）'],
        ]) {
            const opt = el('option', label);
            opt.value = value;
            mode.append(opt);
        }
        const fixed = el('div');
        fixed.className = 'uma-row';
        for (let rank = 0; rank < 4; rank++) {
            const input = this.numberInput(
                () => this.rule.uma[rank],
                (v) => (this.rule.uma[rank] = v),
            );
            fixed.append(`${rank + 1}位 `, input);
        }
        const floating = el('div');
        for (let floaters = 0; floaters <= 4; floaters++) {
            const row = el('div');
            row.className = 'uma-row';
            row.append(`浮き${floaters}人：`);
            for (let rank = 0; rank < 4; rank++) {
                const input = this.numberInput(
                    () => this.rule.floating_uma?.[floaters][rank] ?? 0,
                    (v) => (this.rule.floating_uma[floaters][rank] = v),
                );
                row.append(`${rank + 1}位 `, input);
            }
            floating.append(row);
        }
        const show = () => {
            const isFloating = this.rule.floating_uma != null;
            mode.value = isFloating ? 'floating' : 'fixed';
            fixed.hidden = isFloating;
            floating.hidden = !isFloating;
        };
        mode.onchange = () => {
            // Start the floating table from the fixed rank points.
            this.rule.floating_uma =
                mode.value === 'floating' ? Array.from({ length: 5 }, () => [...this.rule.uma]) : null;
            for (const fill of this.fillers) fill();
            this.changed(true);
        };
        this.fillers.push(show);
        const note = el('div', '単位は千点。オカは順位点に含める');
        note.className = 'note';
        wrap.append(mode, fixed, floating, note);
        return wrap;
    }
}

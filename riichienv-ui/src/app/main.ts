import { initWasm } from '../wasm/loader';
import { PracticeScreen } from './practice';
import { RuleEditor } from './rule_editor';

/** Entry of app.html: the screens of the simulator (docs/design.md section 8.3). */
async function main() {
    await initWasm();

    const screens = document.querySelectorAll<HTMLElement>('[data-screen]');
    const tabs = document.querySelectorAll<HTMLButtonElement>('[data-tab]');
    const show = (name: string) => {
        screens.forEach((s) => (s.hidden = s.dataset.screen !== name));
        tabs.forEach((t) => t.setAttribute('aria-pressed', String(t.dataset.tab === name)));
    };
    tabs.forEach((t) => (t.onclick = () => show(t.dataset.tab!)));

    const editor = new RuleEditor(document.querySelector<HTMLElement>('[data-screen="rule"]')!);
    const practice = new PracticeScreen(document.querySelector<HTMLElement>('[data-screen="practice"]')!, () => ({
        json: editor.ruleJson(),
        name: editor.displayName(),
    }));
    editor.onChange = () => practice.refreshRule();
    show('rule');
}

main().catch((e) => {
    document.body.textContent = `起動できませんでした：${e}`;
});

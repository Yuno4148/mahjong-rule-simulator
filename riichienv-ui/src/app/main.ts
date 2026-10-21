import { initWasm } from '../wasm/loader';
import { RuleEditor } from './rule_editor';

/** Entry of app.html: the screens of the simulator (docs/design.md section 8.3). */
async function main() {
    await initWasm();

    const screens = document.querySelectorAll<HTMLElement>('[data-screen]');
    const tabs = document.querySelectorAll<HTMLButtonElement>('[data-tab]');
    const show = (name: string) => {
        screens.forEach((s) => (s.hidden = s.dataset.screen !== name));
        tabs.forEach((t) => t.classList.toggle('active', t.dataset.tab === name));
    };
    tabs.forEach((t) => (t.onclick = () => show(t.dataset.tab!)));

    new RuleEditor(document.querySelector<HTMLElement>('[data-screen="rule"]')!);
    show('rule');
}

main().catch((e) => {
    document.body.textContent = `起動できませんでした：${e}`;
});

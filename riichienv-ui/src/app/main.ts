import { initWasm } from '../wasm/loader';
import { el } from './dom';
import { LogScreen } from './logs';
import { PracticeScreen } from './practice';
import { startProbe } from './probe';
import { RuleEditor } from './rule_editor';
import { SetupScreen } from './setup';

/**
 * Entry of app.html: the menu and the screens it opens (docs/design.md
 * section 8.3). The game preparation and the rule settings go back to it with
 * メニューへ; 対局を始める brings the game (the log viewer) to the front.
 */
async function main() {
    // TEMPORARY: what the browser gives the page, shown over the screens (see probe.ts).
    startProbe();
    await initWasm();

    const section = (name: string) => document.querySelector<HTMLElement>(`[data-screen="${name}"]`)!;
    const screens = document.querySelectorAll<HTMLElement>('[data-screen]');
    const setup = new SetupScreen(section('setup'));
    const practice = new PracticeScreen(section('practice'));
    new RuleEditor(section('rule'));
    const logs = new LogScreen(section('logs'));

    const show = (name: string) => {
        if (name !== 'practice') practice.stop();
        if (name === 'setup') setup.refresh();
        if (name === 'logs') logs.refresh();
        screens.forEach((s) => (s.hidden = s.dataset.screen !== name));
    };
    for (const name of ['setup', 'rule']) {
        const back = el('button', 'メニューへ');
        back.onclick = () => show('menu');
        const screen = section(name);
        let bar = screen.querySelector<HTMLElement>(':scope > .toolbar');
        if (!bar) {
            bar = el('div');
            bar.className = 'toolbar';
            screen.prepend(bar);
        }
        bar.prepend(back);
    }
    section('menu')
        .querySelectorAll<HTMLButtonElement>('[data-go]')
        .forEach((b) => (b.onclick = () => show(b.dataset.go!)));
    practice.onMenu = () => show('menu');
    logs.onMenu = () => show('menu');
    setup.onStart = (settings) => {
        show('practice');
        practice.start(settings);
    };
    show('menu');
}

main().catch((e) => {
    document.body.textContent = `起動できませんでした：${e}`;
});

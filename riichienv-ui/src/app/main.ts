import { initWasm } from '../wasm/loader';
import { el } from './dom';
import { LogScreen } from './logs';
import { PracticeScreen } from './practice';
import { startProbe } from './probe';
import { RuleEditor } from './rule_editor';
import { ScreenFrame } from './screen_frame';
import { SetupScreen } from './setup';

/**
 * Entry of app.html: the menu and the screens it opens (docs/design.md
 * section 8.3), all in the same frame (ScreenFrame). The game preparation and
 * the rule settings go back to it with メニューへ; 対局を始める brings the
 * game (the log viewer) to the front.
 */
async function main() {
    // Only with ?probe in the address: what the browser gives the page, over the screens (see probe.ts).
    if (new URLSearchParams(location.search).has('probe')) startProbe();
    const frame = new ScreenFrame(document.querySelectorAll<HTMLElement>('[data-screen]'));
    await initWasm();

    const section = (name: string) => document.querySelector<HTMLElement>(`[data-screen="${name}"]`)!;
    const setup = new SetupScreen(section('setup'));
    const practice = new PracticeScreen(section('practice'));
    new RuleEditor(section('rule'));
    const logs = new LogScreen(section('logs'));

    const show = (name: string) => {
        if (name !== 'practice') practice.stop();
        if (name === 'setup') setup.refresh();
        if (name === 'logs') logs.refresh();
        frame.show(name);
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

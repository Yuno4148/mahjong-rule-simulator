import { initWasm } from '../wasm/loader';
import { el } from './dom';
import { LogScreen } from './logs';
import { PracticeScreen } from './practice';
import { startProbe } from './probe';
import { RuleEditor } from './rule_editor';
import { SetupScreen } from './setup';

/**
 * The Home Screen app (iOS). Opened sideways, iOS can keep the height of the
 * upright status bar empty at the top of the screen and give the page only
 * the rest (all its heights but lvh then fall short). The screens of the
 * table (TABLE_SCREENS) are then part of the page, the whole screen tall
 * (app.html: .standalone), and the page is moved to its end whenever one is
 * shown or the screen turns, so that they start at the top of the screen;
 * when nothing is kept empty, the page has no room to move and stays.
 */
const HOME_SCREEN_APP = (navigator as Navigator & { standalone?: boolean }).standalone === true;
const TABLE_SCREENS = ['practice', 'logs'];

/**
 * Entry of app.html: the menu and the screens it opens (docs/design.md
 * section 8.3). The game preparation and the rule settings go back to it with
 * メニューへ; 対局を始める brings the game (the log viewer) to the front.
 */
async function main() {
    if (HOME_SCREEN_APP) document.documentElement.classList.add('standalone');
    // TEMPORARY: what the browser gives the page, shown over the screens (see probe.ts).
    startProbe();
    await initWasm();

    const section = (name: string) => document.querySelector<HTMLElement>(`[data-screen="${name}"]`)!;
    const screens = document.querySelectorAll<HTMLElement>('[data-screen]');
    const setup = new SetupScreen(section('setup'));
    const practice = new PracticeScreen(section('practice'));
    new RuleEditor(section('rule'));
    const logs = new LogScreen(section('logs'));

    let shown = '';
    // The Home Screen app: the page to its end while a screen of the table is shown (see HOME_SCREEN_APP).
    const toPageEnd = () => {
        if (!HOME_SCREEN_APP || !TABLE_SCREENS.includes(shown)) return;
        requestAnimationFrame(() => window.scrollTo(0, document.documentElement.scrollHeight));
    };
    window.addEventListener('resize', toPageEnd);
    const show = (name: string) => {
        if (name !== 'practice') practice.stop();
        if (name === 'setup') setup.refresh();
        if (name === 'logs') logs.refresh();
        screens.forEach((s) => (s.hidden = s.dataset.screen !== name));
        shown = name;
        toPageEnd();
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

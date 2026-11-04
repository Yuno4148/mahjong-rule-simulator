/**
 * The frame every screen of the app is shown in (docs/design.md 8.5, 画面の枠):
 * the area really shown. In a browser each screen is fixed to the edges of the
 * window and scrolls in itself (app.html, [data-screen]).
 *
 * In the Home Screen app (iOS), opened sideways, iOS can keep the height of
 * the upright status bar empty at the top of the screen and give the page only
 * the rest (all its heights but lvh then fall short). There the screens are
 * part of the page, the whole screen tall (app.html, .standalone), and the
 * page is moved to its end whenever a screen is shown or the screen turns, so
 * that the screen starts at the top of the screen. When nothing is kept empty,
 * the page has no room to move and stays.
 */
const HOME_SCREEN_APP = (navigator as Navigator & { standalone?: boolean }).standalone === true;

export class ScreenFrame {
    private screens: HTMLElement[];

    /** The frame of `screens` (each named by its data-screen), none of them shown yet. */
    constructor(screens: Iterable<HTMLElement>) {
        this.screens = [...screens];
        if (HOME_SCREEN_APP) {
            document.documentElement.classList.add('standalone');
            window.addEventListener('resize', () => this.toPageEnd());
        }
    }

    /** Show the screen `name` alone. */
    show(name: string) {
        for (const screen of this.screens) screen.hidden = screen.dataset.screen !== name;
        this.toPageEnd();
    }

    /** The Home Screen app: the page to its end, so that the screen starts at the top of the screen. */
    private toPageEnd() {
        if (!HOME_SCREEN_APP) return;
        requestAnimationFrame(() => window.scrollTo(0, document.documentElement.scrollHeight));
    }
}

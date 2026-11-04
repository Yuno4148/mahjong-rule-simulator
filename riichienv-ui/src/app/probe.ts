/**
 * The check display (docs/design.md 8.5, 確認用の表示), only when the page's
 * address has ?probe (main.ts): shows over every screen what the browser gives
 * the page. It found why the iPhone's Home Screen app, opened sideways, showed
 * the screens shifted down (see screen_frame.ts), and is kept for such causes.
 *
 * - The numbers (top centre): the screen, the window, the page's area, the
 *   viewport units, the visible area and the scroll, the safe area, the game's
 *   screen and the table's view, how the page is open, and the seconds since
 *   it opened. They follow every half second.
 * - A magenta frame: the area fixed elements take (where the game's screen is).
 * - A cyan line: the top of the page itself.
 *
 * None of it takes a touch, and none of it makes the page taller.
 */
const UNITS = ['100dvh', '100svh', '100lvh', '100vh'];

export function startProbe(): void {
    const frame = el({
        position: 'fixed',
        inset: '0',
        border: '2px solid #ff00ff',
        boxSizing: 'border-box',
        zIndex: '99998',
    });
    const pageTop = el({
        position: 'absolute',
        left: '0',
        top: '0',
        width: '100%',
        height: '0',
        borderTop: '2px solid #00ffff',
        zIndex: '99999',
    });
    // The measuring parts, inside a fixed box that cuts them off, so that the page keeps its height.
    const hold = el({
        position: 'fixed',
        left: '0',
        top: '0',
        width: '0',
        height: '0',
        overflow: 'hidden',
        visibility: 'hidden',
    });
    const units = UNITS.map((h) => el({ position: 'absolute', left: '0', top: '0', width: '1px', height: h }));
    const safe = el({
        position: 'absolute',
        left: '0',
        top: '0',
        width: '0',
        height: '0',
        padding:
            'env(safe-area-inset-top) env(safe-area-inset-right) env(safe-area-inset-bottom) env(safe-area-inset-left)',
    });
    hold.append(...units, safe);
    const text = el({
        position: 'fixed',
        top: '8px',
        left: '50%',
        transform: 'translateX(-50%)',
        zIndex: '99999',
        background: 'rgba(0, 0, 0, 0.75)',
        color: '#ffffff',
        font: '11px/1.4 system-ui, sans-serif',
        padding: '4px 8px',
        borderRadius: '6px',
        whiteSpace: 'pre',
    });
    document.body.append(frame, pageTop, hold, text);

    const px = (v: string) => Math.round(Number.parseFloat(v) || 0);
    const span = (selector: string) => {
        const found = document.querySelector(selector);
        if (!found) return '-';
        const b = found.getBoundingClientRect();
        return `${Math.round(b.top)}..${Math.round(b.bottom)}`;
    };
    const update = () => {
        const vv = window.visualViewport;
        const s = getComputedStyle(safe);
        const root = document.documentElement;
        const standalone = (navigator as Navigator & { standalone?: boolean }).standalone;
        text.textContent = [
            `画面 ${screen.width}×${screen.height}  窓 ${innerWidth}×${innerHeight}  枠 ${root.clientWidth}×${root.clientHeight}`,
            UNITS.map((u, i) => `${u.slice(3)} ${units[i].offsetHeight}`).join('  '),
            `見える範囲 ${vv ? `${Math.round(vv.width)}×${Math.round(vv.height)} 上${Math.round(vv.offsetTop)} 左${Math.round(vv.offsetLeft)} 倍${vv.scale.toFixed(2)}` : '-'}  スクロール ${Math.round(scrollX)},${Math.round(scrollY)}`,
            `安全域 上${px(s.paddingTop)} 右${px(s.paddingRight)} 下${px(s.paddingBottom)} 左${px(s.paddingLeft)}  対局の面 ${span('[data-screen="practice"]')}  卓 ${span('#practice-board > div')}`,
            `ホーム画面 ${standalone} ${matchMedia('(display-mode: standalone)').matches}  向き ${matchMedia('(orientation: landscape)').matches ? '横' : '縦'}  開いてから ${Math.round(performance.now() / 1000)}秒`,
        ].join('\n');
    };
    update();
    setInterval(update, 500);
    window.addEventListener('resize', update);
}

/** A part of the probe with `style`, taking no touch. */
function el(style: Partial<CSSStyleDeclaration>): HTMLElement {
    const div = document.createElement('div');
    Object.assign(div.style, style, { pointerEvents: 'none' });
    return div;
}

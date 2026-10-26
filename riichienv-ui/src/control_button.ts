import { ICON_CLOSE } from './icons';

/**
 * A button of the controls over the table (the playback panel, 閉じる): its
 * symbol over its name, with one look for all (re-control in styles.ts).
 */
export function controlButton(
    name: string,
    icon: string,
    onClick: (btn: HTMLButtonElement) => void,
): HTMLButtonElement {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 're-control';
    btn.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${icon}</svg><span>${name}</span>`;
    btn.onclick = () => onClick(btn);
    return btn;
}

/**
 * 閉じる: removes `overlay` (the result of a hand, the round list). It is the
 * one action there, so it is the primary one (re-primary).
 */
export function closeButton(overlay: HTMLElement): HTMLButtonElement {
    const btn = controlButton('閉じる', ICON_CLOSE, () => overlay.remove());
    btn.classList.add('re-primary');
    return btn;
}

import { COLORS, RYUKYOKU_REASONS, YAKU_MAP } from '../constants';
import { closeButton } from '../control_button';
import { ICON_ARROW_LEFT, ICON_ARROW_RIGHT } from '../icons';
import type { BoardState } from '../types';
import { HandRenderer } from './hand_renderer';
import { TileRenderer } from './tile_renderer';

/**
 * The result of a hand, in a frame of a fixed shape that takes the same share
 * of the view whatever it shows (re-result in styles.ts). Its rows: ツモ or
 * ロン with the round and its counters, and the dora indicators; the hand;
 * where the points come from (the yaku, what they come to, the counters and
 * the riichi sticks) beside where they go (the seats where they sit). What
 * is in a row fits it however much there is (more dora, more melds, more
 * yaku), so the frame keeps its size and no row is left half empty. Each
 * thing is shown once; who won and who paid are shown by the seats and
 * arrows, not written out.
 */
export class ResultRenderer {
    static renderModal(results: any[], state: BoardState, viewpoint = 0): HTMLElement {
        const { modal, frame } = ResultRenderer.frame();
        const renderPage = (idx: number) => {
            frame.replaceChildren();
            const res = results[idx];
            const score = res.score;
            const actor = res.actor;

            const head = ResultRenderer.head(actor === res.target ? 'ツモ' : 'ロン', state);
            if (results.length > 1) head.appendChild(ResultRenderer.pager(idx, results.length, renderPage));
            head.appendChild(ResultRenderer.doraRow(state, res));
            frame.appendChild(head);

            frame.appendChild(ResultRenderer.handRow(state, res));

            // Where the points come from, top to bottom, beside where they go (the seats).
            const cause = ResultRenderer.div('re-result-cause');
            if (score) cause.append(ResultRenderer.yakuList(score), ResultRenderer.value(score, res));
            else cause.appendChild(ResultRenderer.div('re-muted', '点数を計算できませんでした'));
            frame.appendChild(cause);
            ResultRenderer.fitText(cause, frame);

            if (res.deltas) frame.appendChild(ResultRenderer.seats(state, res.deltas, viewpoint, actor));
        };
        renderPage(0);
        return modal;
    }

    static renderRyukyokuModal(
        details: { reason?: string; deltas?: number[]; scores?: number[] },
        state: BoardState,
        viewpoint = 0,
    ): HTMLElement {
        const { modal, frame } = ResultRenderer.frame();
        frame.classList.add('re-result-draw');
        const reason =
            details.reason === 'Error'
                ? 'エラー（罰則）'
                : (RYUKYOKU_REASONS[details.reason ?? ''] ?? details.reason ?? '流局');
        const head = ResultRenderer.head(reason, state);
        if (details.reason === 'Error') (head.firstChild as HTMLElement).style.color = COLORS.error;
        frame.appendChild(head);
        if (details.deltas && details.deltas.length >= 3) {
            frame.appendChild(ResultRenderer.seats(state, details.deltas, viewpoint, null));
        }
        return modal;
    }

    /** The yaku and their han, in two columns when many. */
    private static yakuList(score: any): HTMLElement {
        const list = document.createElement('ul');
        list.className = 're-yaku';
        const sorted = (score.yaku ?? [])
            .map((id: number, i: number) => [id, score.yaku_han?.[i]])
            .sort((a: number[], b: number[]) => a[0] - b[0]);
        if (sorted.length > 6) list.classList.add('re-yaku-two');
        sorted.forEach(([id, han]: number[]) => {
            const li = document.createElement('li');
            li.appendChild(ResultRenderer.div('', YAKU_MAP[id] || `役 ${id}`));
            if (han !== undefined)
                li.appendChild(ResultRenderer.div('re-muted', ResultRenderer.hanText(han, !!score.yakuman)));
            list.appendChild(li);
        });
        return list;
    }

    /**
     * What the yaku come to: the han and fu, the limit and the hand's points;
     * then what the counters and the riichi sticks on the table add, all of
     * which the winner takes (its change on its seat).
     */
    private static value(score: any, res: any): HTMLElement {
        const list = document.createElement('ul');
        list.className = 're-value';
        const row = (cls: string, name: HTMLElement, value: string) => {
            const li = document.createElement('li');
            li.className = cls;
            li.append(name, ResultRenderer.div('re-value-num', value));
            list.appendChild(li);
        };
        const isYakuman = score.yakuman ?? score.yaku?.some((y: number) => y >= 35) ?? false;
        const isKazoe = !isYakuman && score.han >= 13;
        // Yakuman hands are not scored by han/fu. Keep them for kazoe yakuman.
        const name = ResultRenderer.div('re-value-name', !isYakuman || isKazoe ? `${score.han}翻 ${score.fu}符` : '');
        const limit = ResultRenderer.getLimitInfo(score.han, score.fu, isYakuman, isKazoe);
        if (limit) name.appendChild(ResultRenderer.div(`limit-banner ${limit.css}`, limit.text));
        const honba = score.honba_points ?? 0;
        row('re-value-hand', name, `${score.points - honba}`);
        if (honba > 0) row('', ResultRenderer.div('re-value-name', '本場'), `+${honba}`);
        if (res.deltas) {
            const paid = res.deltas.reduce(
                (t: number, d: number, i: number) => (i !== res.actor && d < 0 ? t - d : t),
                0,
            );
            const sticks = res.deltas[res.actor] - paid;
            if (sticks > 0) row('', ResultRenderer.div('re-value-name', '供託'), `+${sticks}`);
        }
        return list;
    }

    /** The head: what happened, then the round and its counters (as on the centre box). */
    private static head(what: string, state: BoardState): HTMLElement {
        const head = ResultRenderer.div('re-result-head');
        const pc = state.players.length;
        const round = `${'東南西北'[Math.floor(state.round / pc)] ?? '東'}${(state.round % pc) + 1}局 ${state.honba}本場`;
        head.append(ResultRenderer.div('re-result-what', what), ResultRenderer.div('re-result-round', round));
        return head;
    }

    /**
     * The largest size of text, between 3.0% and 4.4% of the frame's height
     * (the seats' smaller and larger text), at which what is in `box` fits
     * it; again when its size changes or the fonts arrive.
     */
    private static fitText(box: HTMLElement, frame: HTMLElement) {
        const fit = () => {
            const h = frame.clientHeight;
            if (!h) return;
            let lo = h * 0.03;
            let hi = h * 0.044;
            for (let i = 0; i < 8; i++) {
                const mid = (lo + hi) / 2;
                box.style.fontSize = `${mid}px`;
                if (box.scrollHeight <= box.clientHeight && box.scrollWidth <= box.clientWidth) lo = mid;
                else hi = mid;
            }
            box.style.fontSize = `${lo}px`;
        };
        new ResizeObserver(fit).observe(box);
        document.fonts?.ready.then(fit);
    }

    /** A strip of tiles in their 2D sizes, zoomed to fit `row`; again when its size changes or the fonts arrive. */
    private static fitStrip(row: HTMLElement, strip: HTMLElement) {
        const fit = () => {
            strip.style.zoom = '1';
            const z = Math.min(row.clientHeight / strip.offsetHeight, row.clientWidth / strip.offsetWidth);
            if (z > 0 && Number.isFinite(z)) strip.style.zoom = String(z);
        };
        new ResizeObserver(fit).observe(row);
        document.fonts?.ready.then(fit);
    }

    private static tile(t: string): HTMLElement {
        const d = document.createElement('div');
        Object.assign(d.style, { width: '40px', height: '56px' });
        d.innerHTML = TileRenderer.getTileHtml(t);
        return d;
    }

    /** The dora and ura dora indicators (up to five each), fitted to the rest of the head. */
    private static doraRow(state: BoardState, res: any): HTMLElement {
        const row = ResultRenderer.div('re-result-dora');
        const strip = ResultRenderer.div('re-result-strip');
        for (const [label, tiles] of [
            ['ドラ', state.doraMarkers],
            ['裏ドラ', res.uraMarkers],
        ] as [string, string[] | undefined][]) {
            if (!tiles?.length) continue;
            const g = ResultRenderer.div('re-strip-group re-strip-dora');
            g.appendChild(ResultRenderer.div('re-strip-label', label));
            tiles.forEach((t) => g.appendChild(ResultRenderer.tile(t)));
            strip.appendChild(g);
        }
        row.appendChild(strip);
        ResultRenderer.fitStrip(row, strip);
        return row;
    }

    /**
     * The overlay and the frame in it, and the grid inside the frame that
     * takes what is shown (sized by the frame), with 閉じる in its bottom
     * right corner; a click on the frame stays in it.
     */
    private static frame(): { modal: HTMLElement; frame: HTMLElement } {
        const modal = ResultRenderer.div('re-modal-overlay re-result-overlay');
        const box = ResultRenderer.div('re-result');
        box.onclick = (e) => e.stopPropagation();
        const frame = ResultRenderer.div('re-result-grid');
        const close = ResultRenderer.div('re-result-close');
        close.appendChild(closeButton(modal));
        box.append(frame, close);
        modal.appendChild(box);
        return { modal, frame };
    }

    private static div(className: string, text?: string): HTMLElement {
        const d = document.createElement('div');
        if (className) d.className = className;
        if (text !== undefined) d.textContent = text;
        return d;
    }

    /** The winner's hand: the closed tiles, the winning tile apart, then the melds, fitted to the row. */
    private static handRow(state: BoardState, res: any): HTMLElement {
        const row = ResultRenderer.div('re-result-hand');
        const strip = ResultRenderer.div('re-result-strip');
        const player = state.players[res.actor];
        if (player) {
            const hand = [...player.hand];
            // A tsumo's winning tile is in the hand; show it apart, as a ron's.
            if (res.actor === res.target && res.winningTile) {
                const i = hand.indexOf(res.winningTile);
                if (i >= 0) hand.splice(i, 1);
            }
            const closed = ResultRenderer.div('re-strip-group');
            hand.forEach((t) => closed.appendChild(ResultRenderer.tile(t)));
            strip.appendChild(closed);
            if (res.winningTile) strip.appendChild(ResultRenderer.tile(res.winningTile));
            if (player.melds.length > 0) {
                const melds = ResultRenderer.div('re-strip-group');
                player.melds.forEach((m) => HandRenderer.renderMeld(melds, m, res.actor));
                strip.appendChild(melds);
            }
        }
        row.appendChild(strip);
        ResultRenderer.fitStrip(row, strip);
        return row;
    }

    /** Back and forth between the results of a hand with more than one winner. */
    private static pager(idx: number, total: number, go: (i: number) => void): HTMLElement {
        const pager = ResultRenderer.div('re-result-pager');
        const prev = ResultRenderer.createNavBtn(ICON_ARROW_LEFT, idx > 0);
        prev.onclick = () => idx > 0 && go(idx - 1);
        const next = ResultRenderer.createNavBtn(ICON_ARROW_RIGHT, idx < total - 1);
        next.onclick = () => idx < total - 1 && go(idx + 1);
        pager.append(prev, ResultRenderer.div('', `${idx + 1} / ${total}`), next);
        return pager;
    }

    /**
     * The seats where they sit at the table (the viewer's at the bottom), each
     * with its wind and name, the change of its points (green up, red down)
     * and its points after; the winner's framed in green, and an arrow from
     * each seat that paid to each seat that was paid (the winner; in a drawn
     * hand, the seats in tenpai). Arrows are drawn once the seats are laid
     * out (and again when they move).
     */
    private static seats(state: BoardState, deltas: number[], viewpoint: number, winner: number | null): HTMLElement {
        const pc = state.players.length;
        // Grid cells (column, row) of the seats from the viewer's, counterclockwise.
        const cells =
            pc === 3
                ? [
                      [1, 2],
                      [2, 1],
                      [1, 0],
                  ]
                : [
                      [1, 2],
                      [2, 1],
                      [1, 0],
                      [0, 1],
                  ];
        const at = (i: number) => cells[(i - viewpoint + pc) % pc];
        const map = ResultRenderer.div('re-seats');
        const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
        map.appendChild(svg);
        const cards = state.players.map((p: any, i: number) => {
            const delta = deltas[i] ?? 0;
            const card = ResultRenderer.div(i === winner ? 're-seat re-seat-winner' : 're-seat');
            const [col, row] = at(i);
            card.style.gridArea = `${row + 1} / ${col + 1}`;
            const change = ResultRenderer.div(
                're-seat-change',
                delta > 0 ? `+${delta}` : delta < 0 ? `${delta}` : '±0',
            );
            change.style.color = delta > 0 ? COLORS.accentOnDark : delta < 0 ? COLORS.error : COLORS.textMuted;
            card.append(
                ResultRenderer.div('re-seat-who', ResultRenderer.playerLabel(state, i)),
                change,
                ResultRenderer.div('re-seat-after', `${p.score + delta}`),
            );
            map.appendChild(card);
            return card;
        });
        const paid = winner !== null ? [winner] : deltas.flatMap((d, i) => (d > 0 ? [i] : []));
        if (paid.length === 0) return map;

        const draw = () => {
            const box = map.getBoundingClientRect();
            if (!box.width) return;
            // The screen's px per CSS px of the frame.
            const k = box.width / map.offsetWidth;
            const rect = (el: HTMLElement) => {
                const r = el.getBoundingClientRect();
                return {
                    x: r.left - box.left + r.width / 2,
                    y: r.top - box.top + r.height / 2,
                    w: r.width / 2,
                    h: r.height / 2,
                };
            };
            const arrow = (p: ReturnType<typeof rect>, w: ReturnType<typeof rect>) => {
                const dx = w.x - p.x;
                const dy = w.y - p.y;
                const gap = 4 * k;
                const out = (c: typeof p) =>
                    Math.min(dx ? (c.w + gap) / Math.abs(dx) : 1, dy ? (c.h + gap) / Math.abs(dy) : 1);
                const from = [p.x + dx * out(p), p.y + dy * out(p)];
                const to = [w.x - dx * out(w), w.y - dy * out(w)];
                const a = Math.atan2(dy, dx);
                const head = [-0.5, 0.5].map(
                    (d) => `${to[0] - 10 * k * Math.cos(a + d)} ${to[1] - 10 * k * Math.sin(a + d)}`,
                );
                return `<line x1="${from[0]}" y1="${from[1]}" x2="${to[0]}" y2="${to[1]}" stroke="${COLORS.accentOnDark}" stroke-width="${2 * k}"/><path d="M${to[0]} ${to[1]}L${head[0]}L${head[1]}z" fill="${COLORS.accentOnDark}"/>`;
            };
            const parts = deltas.flatMap((d, i) =>
                d < 0 && !paid.includes(i) ? paid.map((to) => arrow(rect(cards[i]), rect(cards[to]))) : [],
            );
            svg.setAttribute('viewBox', `0 0 ${box.width} ${box.height}`);
            svg.innerHTML = parts.join('');
        };
        new ResizeObserver(draw).observe(map);
        return map;
    }

    private static createNavBtn(svgContent: string, enabled: boolean): HTMLElement {
        const btn = document.createElement('div');
        btn.className = enabled ? 're-nav icon-btn' : 're-nav re-nav-off';
        btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">${svgContent}</svg>`;
        return btn;
    }

    /** A seat as the hand knows it, its wind, and the player's name when the log has one. */
    private static playerLabel(state: BoardState, i: number): string {
        const seat = `${'東南西北'[state.players[i].wind]}家`;
        const name = state.playerNames?.[i];
        return name ? `${seat} ${name}` : seat;
    }

    /** Han of one yaku; in a yakuman win each yakuman counts 13 for each time it counts. */
    private static hanText(han: number, yakuman: boolean): string {
        if (!yakuman) return `${han}翻`;
        const times = han / 13;
        return times === 1 ? '役満' : times === 2 ? 'ダブル役満' : `${times}倍役満`;
    }

    private static getLimitInfo(
        han: number,
        fu: number,
        isYakuman: boolean,
        isKazoe: boolean,
    ): { text: string; css: string } | null {
        if (isYakuman) return { text: '役満', css: 'limit-yakuman' };
        if (isKazoe) return { text: '数え役満', css: 'limit-yakuman' }; // Re-use yakuman style for Kazoe
        if (han >= 11) return { text: '三倍満', css: 'limit-sanbaiman' };
        if (han >= 8) return { text: '倍満', css: 'limit-baiman' };
        if (han >= 6) return { text: '跳満', css: 'limit-haneman' };

        // Mangan Check
        if (han >= 5) return { text: '満貫', css: 'limit-mangan' };
        // Kiriage Mangan: 4 han 30 fu is 7700 (not mangan), 4 han 40 fu is Mangan (8000)
        // 3 Han 70 fu is Mangan (8000)
        if (han === 4 && fu >= 40) return { text: '満貫', css: 'limit-mangan' };
        if (han === 3 && fu >= 70) return { text: '満貫', css: 'limit-mangan' };

        return null;
    }
}

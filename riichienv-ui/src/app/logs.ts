import type { BaseViewer } from '../base_viewer';
import { el } from './dom';
import { listGames, publishedGames, type SavedGame } from './game_store';
import { COLUMNS, choices, isPicked, type ListOrder, sortGames } from './log_list';
import { logViewer } from './practice';

/**
 * The saved games (docs/design.md section 8.3), with the games put next to
 * the page (publishedGames): a table of them, the latest
 * first; pressing a column's heading puts them in its order (again: the other
 * way round); the row under the headings picks out the games of a day, a
 * rule, a length or a place; pressing a game opens its log in the log viewer
 * below the table, as 牌譜 does on the game's result.
 */
export class LogScreen {
    onMenu: (() => void) | null = null;

    /** The screen: it scrolls between the list and the viewer below it (the page itself does not move). */
    private root: HTMLElement;
    private list: HTMLElement;
    private board: HTMLElement;
    private viewer: BaseViewer | null = null;
    private games: SavedGame[] = [];
    private order: ListOrder = { column: 0, ascending: false };
    /** What each column picks the games out by (null: all of them). */
    private picked: (string | null)[] = COLUMNS.map(() => null);

    constructor(root: HTMLElement) {
        root.replaceChildren();
        this.root = root;
        const bar = el('div');
        bar.className = 'toolbar';
        const menu = el('button', 'メニュー');
        menu.onclick = () => this.onMenu?.();
        bar.append(menu);
        this.list = el('div');
        this.list.className = 'log-list';
        const top = el('div');
        top.className = 'log-top';
        top.append(bar, this.list);
        this.board = el('div');
        this.board.className = 'log-board';
        this.board.hidden = true;
        root.append(top, this.board);
    }

    /** The saved games as they are now (a game is saved while it is played), and the games put next to the page. */
    async refresh() {
        const [saved, published] = await Promise.all([listGames().catch((): SavedGame[] => []), publishedGames()]);
        this.games = [...saved, ...published];
        this.render();
    }

    private sortBy(column: number) {
        this.order =
            this.order.column === column ? { column, ascending: !this.order.ascending } : { column, ascending: true };
        this.render();
    }

    private render() {
        const { column, ascending } = this.order;
        const table = el('table');
        const head = el('tr');
        COLUMNS.forEach((c, i) => {
            // Every heading keeps room for the mark, so the columns stay put when the order changes.
            const mark = el('span', i === column && ascending ? '▲' : '▼');
            mark.className = 'sort-mark';
            const th = el('th', c.head);
            th.append(mark);
            if (i === column) th.setAttribute('aria-sort', ascending ? 'ascending' : 'descending');
            th.onclick = () => this.sortBy(i);
            head.append(th);
        });
        const picks = el('tr');
        picks.className = 'picks';
        COLUMNS.forEach((c, i) => {
            const th = el('th');
            if (c.group) {
                const select = el('select');
                const all = el('option', 'すべて');
                all.value = '';
                select.append(all);
                for (const value of choices(this.games, i)) {
                    const option = el('option', value);
                    option.value = value;
                    select.append(option);
                }
                select.value = this.picked[i] ?? '';
                select.onchange = () => {
                    this.picked[i] = select.value || null;
                    this.render();
                };
                th.append(select);
            }
            picks.append(th);
        });
        table.append(head, picks);
        for (const game of sortGames(this.games, this.order)) {
            const row = el('tr');
            // A game picked out of the list is folded away, not removed, so the columns keep their widths.
            if (!isPicked(game, this.picked)) row.className = 'out';
            row.onclick = () => this.open(game);
            for (const c of COLUMNS) row.append(el('td', c.cell(game)));
            table.append(row);
        }
        this.list.replaceChildren(table);
    }

    private open(game: SavedGame) {
        this.viewer?.destroy();
        this.board.hidden = false;
        this.viewer = logViewer(this.board, game.log, game.seat, game.rule);
        this.root.scrollTo({ top: this.board.offsetTop, behavior: 'smooth' });
    }
}

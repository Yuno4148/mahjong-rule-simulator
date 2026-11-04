export const YAKU_MAP: { [key: number]: string } = {
    1: '門前清自摸和',
    2: '立直',
    3: '槍槓',
    4: '嶺上開花',
    5: '海底摸月',
    6: '河底撈魚',
    7: '役牌 白',
    8: '役牌 發',
    9: '役牌 中',
    10: '自風牌',
    11: '場風牌',
    12: '断幺九',
    13: '一盃口',
    14: '平和',
    15: '混全帯幺九',
    16: '一気通貫',
    17: '三色同順',
    18: 'ダブル立直',
    19: '三色同刻',
    20: '三槓子',
    21: '対々和',
    22: '三暗刻',
    23: '小三元',
    24: '混老頭',
    25: '七対子',
    26: '純全帯幺九',
    27: '混一色',
    28: '二盃口',
    29: '清一色',
    30: '一発',
    31: 'ドラ',
    32: '赤ドラ',
    33: '裏ドラ',
    35: '天和',
    36: '地和',
    37: '大三元',
    38: '四暗刻',
    39: '字一色',
    40: '緑一色',
    41: '清老頭',
    42: '国士無双',
    43: '小四喜',
    44: '四槓子',
    45: '九蓮宝燈',
    47: '純正九蓮宝燈',
    48: '四暗刻単騎',
    49: '国士無双十三面待ち',
    34: '抜きドラ',
    50: '大四喜',
    51: '人和',
};

/** Reasons of a ryukyoku event. */
export const RYUKYOKU_REASONS: { [key: string]: string } = {
    exhaustive_draw: '荒牌流局',
    nagashimangan: '流し満貫',
    kyushu_kyuhai: '九種九牌',
    sufuurenta: '四風連打',
    suukansansen: '四槓散了',
    suucha_riichi: '四家立直',
    sanchaho: '三家和',
};

/** Overlay labels of calls and riichi. */
export const CALL_LABELS: { [key: string]: string } = {
    chi: 'チー',
    pon: 'ポン',
    kan: 'カン',
    daiminkan: 'カン',
    ankan: 'カン',
    kakan: 'カン',
    reach: 'リーチ',
    kita: 'キタ',
};

/** How far a tile of the bottom seat's hand picked out to be discarded rises from the row, in board px. */
export const SELECTED_RISE = 16;

/**
 * The one typeface of the viewer (docs/design.md section 8), Noto Sans JP from
 * Google Fonts, then the system's Japanese sans when offline. Its figures are
 * tabular, so changing numbers keep their width.
 */
export const FONT_URL = 'https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;500;700&display=swap';
export const FONT = '"Noto Sans JP", "Hiragino Sans", "Yu Gothic UI", Meiryo, system-ui, sans-serif';

export const COLORS = {
    // Felt table: a radial gradient from the centre to the edge, inside a dark rim.
    boardCenter: '#25684f',
    boardEdge: '#123b2f',
    boardRim: '#0b2620',
    tileBack: '#1f6a58',
    tileBackEdge: '#cfa860',
    // Panels over the table (results, the round list): the centre box's dark
    // green, nearly opaque, with hairlines; the accent green (as on a dark
    // background) and the turn's yellow as on the table, the error red, and
    // a lighter white for what is secondary.
    modalBackground: 'rgba(5, 22, 17, 0.94)',
    tableHeaderBackground: 'rgba(255, 255, 255, 0.06)',
    panelLine: 'rgba(255, 255, 255, 0.14)',
    accentOnDark: '#4cbf96',
    turn: '#ffd25e',
    turnInk: '#2a2000',
    error: '#ff6b6b',
    textMuted: 'rgba(255, 255, 255, 0.64)',
    centerInfoBackground: 'rgba(5, 22, 17, 0.72)',
    centerInfoHover: 'rgba(5, 22, 17, 0.88)',

    highlightBoard: 'rgba(76, 191, 150, 0.18)',

    tableBorder: 'rgba(255, 255, 255, 0.14)',
};

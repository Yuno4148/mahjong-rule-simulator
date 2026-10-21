/**
 * The 30 rule items of the requirements (docs/requirements.md section 5) as
 * form fields. Keys are the GameRule JSON names (riichienv-core/src/rule.rs).
 */

/** GameRule as its JSON object. */
export type Rule = Record<string, any>;

export type Field =
    /** On/off. `label` is shown next to the checkbox. */
    | { kind: 'toggle'; key: string; label: string }
    /** One of fixed values. */
    | { kind: 'select'; key: string; label?: string; options: [value: string | number | boolean, label: string][] }
    | { kind: 'number'; key: string; label: string; step: number; min?: number }
    /** Rank points: fixed (`uma`) or by the number of floating players (`floating_uma`). */
    | { kind: 'uma' };

export interface RuleItem {
    no: string;
    title: string;
    fields: Field[];
}

const ON = 'あり';

export const RULE_ITEMS: RuleItem[] = [
    {
        no: '1',
        title: '持ち点／返し点',
        fields: [
            { kind: 'number', key: 'starting_score', label: '持ち点', step: 1000, min: 0 },
            { kind: 'number', key: 'return_score', label: '返し点', step: 1000, min: 0 },
        ],
    },
    { no: '2', title: '順位点', fields: [{ kind: 'uma' }] },
    { no: '3', title: '赤ドラ', fields: [{ kind: 'toggle', key: 'aka_dora', label: `${ON}（5萬・5筒・5索 各1枚）` }] },
    {
        no: '4',
        title: '役の有無',
        fields: [
            { kind: 'toggle', key: 'ippatsu', label: '一発' },
            { kind: 'toggle', key: 'nagashi_mangan', label: '流し満貫' },
            {
                kind: 'select',
                key: 'renhou',
                label: '人和',
                options: [
                    ['Disabled', 'なし'],
                    ['Mangan', 'あり（4翻の役）'],
                    ['Baiman', 'あり（8翻の役）'],
                    ['Yakuman', 'あり（役満）'],
                ],
            },
        ],
    },
    { no: '5', title: '裏ドラ', fields: [{ kind: 'toggle', key: 'ura_dora', label: ON }] },
    {
        no: '6',
        title: 'カンドラ・カン裏',
        fields: [
            {
                kind: 'select',
                key: 'kan_dora',
                options: [
                    ['Disabled', 'なし'],
                    ['Immediate', 'あり（すぐめくる）'],
                    ['Delayed', 'あり（暗槓はすぐ、明槓・加槓は嶺上ツモの後にめくる）'],
                ],
            },
        ],
    },
    {
        no: '7',
        title: 'ツモ番のないリーチ',
        fields: [
            {
                kind: 'select',
                key: 'riichi_without_draw',
                options: [
                    ['Forbidden', 'なし（山の残り4枚以上が条件）'],
                    ['ExceptHoutei', 'あり（河底牌は不可）'],
                    ['Allowed', 'あり（河底牌でも可）'],
                ],
            },
        ],
    },
    {
        no: '8',
        title: 'リーチ後の暗槓',
        fields: [
            { kind: 'toggle', key: 'riichi_ankan', label: ON },
            { kind: 'toggle', key: 'riichi_ankan_drawn_tile_only', label: '条件：ツモ牌のみ' },
            { kind: 'toggle', key: 'riichi_ankan_keep_mentsu', label: '条件：面子構成が変わらない' },
            { kind: 'toggle', key: 'riichi_ankan_keep_waits', label: '条件：待ちが変わらない' },
            { kind: 'toggle', key: 'riichi_ankan_keep_yaku', label: '条件：手役が減らない' },
        ],
    },
    {
        no: '9',
        title: 'リーチ後のアガリ見送り',
        fields: [{ kind: 'toggle', key: 'riichi_skip_win', label: `${ON}（以後フリテン）` }],
    },
    { no: '10', title: '喰いタン', fields: [{ kind: 'toggle', key: 'kuitan', label: ON }] },
    { no: '11', title: '後付け', fields: [{ kind: 'toggle', key: 'atozuke', label: ON }] },
    { no: '12', title: '同巡内のフリテン', fields: [{ kind: 'toggle', key: 'doujun_furiten', label: ON }] },
    { no: '13', title: '喰い替え', fields: [{ kind: 'toggle', key: 'kuikae_forbidden', label: '禁止（現物・スジ）' }] },
    {
        no: '14',
        title: '複数ロン',
        fields: [
            {
                kind: 'select',
                key: 'multiple_ron',
                options: [
                    ['Atamahane', '頭ハネ'],
                    ['DoubleRon', 'ダブロン（三家和は流局）'],
                    ['TripleRon', 'トリロン'],
                ],
            },
        ],
    },
    {
        no: '15',
        title: '途中流局',
        fields: [
            { kind: 'toggle', key: 'kyuushu_kyuuhai', label: '九種九牌' },
            { kind: 'toggle', key: 'suufon_renda', label: '四風連打' },
            { kind: 'toggle', key: 'suukan_sanra', label: '四槓散了' },
            { kind: 'toggle', key: 'suucha_riichi', label: '四家立直' },
        ],
    },
    { no: '16', title: '切り上げ満貫', fields: [{ kind: 'toggle', key: 'kiriage_mangan', label: ON }] },
    {
        no: '17',
        title: '連風牌の雀頭の符',
        fields: [
            {
                kind: 'select',
                key: 'double_wind_pair_fu',
                options: [
                    [2, '2符'],
                    [4, '4符'],
                ],
            },
        ],
    },
    { no: '18', title: '嶺上開花のツモ符', fields: [{ kind: 'toggle', key: 'rinshan_tsumo_fu', label: '2符' }] },
    {
        no: '19',
        title: '数え役満',
        fields: [{ kind: 'toggle', key: 'kazoe_yakuman', label: `${ON}（13翻以上は役満の点数）` }],
    },
    {
        no: '20',
        title: 'ダブル役満',
        fields: [
            { kind: 'number', key: 'yakuman_limit', label: '役満の複合の上限（0は上限なし）', step: 1, min: 0 },
            { kind: 'toggle', key: 'is_kokushi_musou_13machi_double', label: '国士無双十三面待ちをダブル役満' },
            { kind: 'toggle', key: 'is_suuankou_tanki_double', label: '四暗刻単騎をダブル役満' },
            { kind: 'toggle', key: 'is_junsei_chuurenpoutou_double', label: '純正九蓮宝燈をダブル役満' },
            { kind: 'toggle', key: 'is_daisuushii_double', label: '大四喜をダブル役満' },
        ],
    },
    {
        no: '21',
        title: '包（責任払い）',
        fields: [
            { kind: 'toggle', key: 'pao_daisangen', label: '大三元' },
            { kind: 'toggle', key: 'pao_daisuushii', label: '大四喜' },
            { kind: 'toggle', key: 'pao_suukantsu', label: '四槓子' },
        ],
    },
    {
        no: '22',
        title: '国士無双の暗槓ロン',
        fields: [{ kind: 'toggle', key: 'allows_ron_on_ankan_for_kokushi_musou', label: ON }],
    },
    {
        no: '23',
        title: 'ノーテン罰符',
        fields: [
            { kind: 'number', key: 'noten_penalty', label: '場に払う点数', step: 300, min: 0 },
            { kind: 'toggle', key: 'formal_tenpai', label: '形式テンパイ' },
        ],
    },
    {
        no: '24',
        title: '連荘の条件',
        fields: [
            {
                kind: 'select',
                key: 'renchan_on_abortive_draw',
                options: [
                    [false, '親のアガリ・テンパイ'],
                    [true, '親のアガリ・テンパイ・途中流局'],
                ],
            },
        ],
    },
    {
        no: '25',
        title: '本場の点数',
        fields: [{ kind: 'number', key: 'honba_points', label: '1本場の点数', step: 300, min: 0 }],
    },
    { no: '26', title: 'アガリ止め・テンパイ止め', fields: [{ kind: 'toggle', key: 'agari_yame', label: ON }] },
    { no: '27', title: 'トビ', fields: [{ kind: 'toggle', key: 'tobi', label: `${ON}（0点未満）` }] },
    {
        no: '28',
        title: '西入',
        fields: [{ kind: 'toggle', key: 'nishi_iri', label: `${ON}（サドンデス。東風戦では南入）` }],
    },
    {
        no: '29',
        title: '終了時に残った供託',
        fields: [
            {
                kind: 'select',
                key: 'leftover_deposit_to_top',
                options: [
                    [true, 'トップ取り'],
                    [false, '誰も受け取らない'],
                ],
            },
        ],
    },
    {
        no: '30',
        title: '同点時の順位点',
        fields: [
            {
                kind: 'select',
                key: 'uma_tie_split',
                options: [
                    [true, '等分'],
                    [false, '上家取り'],
                ],
            },
        ],
    },
    {
        no: '',
        title: '包の払い方',
        fields: [
            {
                kind: 'toggle',
                key: 'yakuman_pao_is_liability_only',
                label: '包の対象の役満の分だけを包の者が払う（雀魂）',
            },
        ],
    },
    {
        no: '',
        title: '親の第一打の記録',
        fields: [{ kind: 'toggle', key: 'dealer_first_discard_is_tedashi', label: '手出しとして記録する（雀魂）' }],
    },
];

/** GameRule keys edited by the `uma` field. */
export const UMA_KEYS = ['uma', 'floating_uma'];

export const PRESET_LABELS: Record<string, string> = {
    renmei: '連盟（日本プロ麻雀連盟公式ルール）',
    saikouisen: '最高位戦',
    kyoukai: '協会（日本プロ麻雀協会）',
    wrc: 'WRC',
    tenhou: '天鳳',
    mjsoul: '雀魂',
};

/** Every GameRule key the form edits. */
export function ruleKeys(): string[] {
    return RULE_ITEMS.flatMap((item) => item.fields.flatMap((f) => (f.kind === 'uma' ? UMA_KEYS : [f.key])));
}

/** The lengths of a game: the engine's game mode and its name. */
export const GAME_MODES: [string, string][] = [
    ['4p-half', '半荘戦'],
    ['4p-east', '東風戦'],
    ['4p-single', '1局'],
];

/** The seats, by their wind at the start of the game. */
export const SEATS = ['東家', '南家', '西家', '北家'];

/** The name of a game's length (one of GAME_MODES). */
export const modeName = (mode: string) => GAME_MODES.find(([value]) => value === mode)?.[1] ?? mode;

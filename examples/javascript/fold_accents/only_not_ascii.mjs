const NOT_ASCII = /[^\x00-\x7f]+/g;

const withoutAccents = (run) => run.normalize("NFD").replace(/[\u0300-\u036f]/g, "");

/** Lowercase text without accents, to compare what people type with what is written. */
export default function foldAccents(text) {
  // It looks faster because most letters are ASCII, but calling a function per letter costs more
  // than letting the engine go over the whole text.
  return text.replace(NOT_ASCII, withoutAccents).toLowerCase();
}

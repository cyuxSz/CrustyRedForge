/** Lowercase text without accents, to compare what people type with what is written. */
export default function foldAccents(text) {
  return text.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
}

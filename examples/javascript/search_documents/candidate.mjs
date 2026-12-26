const fold = (text) => text.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();

const foldedDocs = new WeakMap();

/** Folded text of a document, kept until its title or its body change. */
function foldedText(doc) {
  const kept = foldedDocs.get(doc);
  if (kept && kept.title === doc.title && kept.body === doc.body) return kept.text;
  const text = fold(`${doc.title} ${doc.body}`);
  foldedDocs.set(doc, { title: doc.title, body: doc.body, text });
  return text;
}

/** Positions of the documents that have every word of the query, ignoring accents and case. */
export default function searchDocuments(docs, query) {
  const words = fold(query).split(/\s+/).filter(Boolean);
  const found = [];
  docs.forEach((doc, position) => {
    const text = foldedText(doc);
    if (words.every((word) => text.includes(word))) found.push(position);
  });
  return found;
}

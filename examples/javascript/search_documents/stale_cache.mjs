const fold = (text) => text.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();

const foldedDocs = new WeakMap();

/** Wrong on purpose: it never notices that a document was edited. */
export default function searchDocuments(docs, query) {
  const words = fold(query).split(/\s+/).filter(Boolean);
  const found = [];
  docs.forEach((doc, position) => {
    if (!foldedDocs.has(doc)) foldedDocs.set(doc, fold(`${doc.title} ${doc.body}`));
    const text = foldedDocs.get(doc);
    if (words.every((word) => text.includes(word))) found.push(position);
  });
  return found;
}

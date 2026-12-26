const fold = (text) => text.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();

/** Positions of the documents that have every word of the query, ignoring accents and case. */
export default function searchDocuments(docs, query) {
  const words = fold(query).split(/\s+/).filter(Boolean);
  const found = [];
  docs.forEach((doc, position) => {
    const text = fold(`${doc.title} ${doc.body}`);
    if (words.every((word) => text.includes(word))) found.push(position);
  });
  return found;
}

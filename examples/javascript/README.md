# JavaScript (experimental)

Each folder has a function as it would be written for a web page (`original.mjs`), other versions of
it that are still plain JavaScript and the inputs to compare them (`cases.json`).

- `search_documents`: finds documents by words. `candidate.mjs` keeps the folded text of each
  document and wins; `stale_cache.mjs` does the same without noticing edits and is rejected.
- `fold_accents`: removes accents. `only_not_ascii.mjs` skips the ASCII letters and is slower, so the
  original stays.

```
redforge js --original search_documents/original.mjs \
  --candidate search_documents/candidate.mjs --cases search_documents/cases.json
```

A kernel is one file whose default export is a pure, synchronous function. A candidate must return
exactly the same, leave its arguments the same and notice when shared data was edited. It loses
points when it is much longer or more tangled than the original.

Times come from Node (V8). Safari and Firefox use other engines, so measure there too before
trusting a small gain. Node's permission model blocks files and child processes but not the
network, and it is no protection against hostile code; `redforge doctor` says which isolation is
active on this machine.

# 08-knowledge-graph-agent — text → knowledge graph (offline)

Extracts entities and relations from plain text with heuristics, builds a
graph, answers neighbour queries, and exports Graphviz DOT. Std-only Rust,
no crates, no network.

## Run

```sh
cargo run                                  # built-in sample text
cargo run -- --query Venkat
cargo run -- --dot > graph.dot             # render: dot -Tpng graph.dot -o graph.png
cargo run -- "Ada Lovelace built Analytical Engine. Ada Lovelace knows Charles Babbage."
cargo run -- --file notes.txt --query Muscat
cargo test
```

Example:

```
Entities (9):
  Devagentic OS (degree 4)
  Venkat (degree 4)
  ...
Relations (10):
  Venkat -[founded]-> Devagentic OS
  Kaavyansh -[knows]-> Venkat
```

## Design

- **Entities**: maximal runs of capitalised words ("Farhad Nishad",
  "Devagentic OS"). Sentence starters are filtered: a lone capitalised word
  at a sentence start counts only if it also appears capitalised
  mid-sentence, so "Yesterday …" never becomes an entity.
- **Relations**: verb phrases between two nearby entities from a table
  (`works at`, `is part of`, `founded`, `built`, `knows`, …), longest match
  wins, normalised to `snake_case` labels.
- **Graph**: `BTreeSet` nodes/edges (deterministic order, free dedupe).
  Neighbour query is case-insensitive with substring fallback and shows
  both incoming and outgoing edges.
- **DOT export**: quoted/escaped labels, ready for Graphviz.

## Plug in a real LLM / embeddings later

- Replace `extract` with an LLM/NER extractor emitting the same
  `(from, relation, to)` triples — graph, queries and DOT stay unchanged.
- Resolve aliases ("kps" = "Kaavyansh") via embeddings or an LLM pass.
- Multi-hop questions ("who knows someone in Muscat?") = BFS over `neighbours`.

## License

AGPL-3.0-only. See [../LICENSE](../LICENSE).

## UI

Agent Console (Raylight design, same for all 20 tools): `cargo run --bin ui -- 7878`, then open http://127.0.0.1:7878 — see [UI.md](UI.md).

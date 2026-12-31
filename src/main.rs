//! 08-knowledge-graph-agent: heuristic entity/relation extraction into a
//! graph, neighbour queries, Graphviz DOT export. No crates, no network.
//! A real NER/LLM extractor would replace `extract` and keep the graph.
use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::hash::{BuildHasherDefault, Hasher};

/// FxHash-style hasher: std SipHash is needlessly slow for short name keys
/// in a local, non-adversarial graph.
#[derive(Default)]
struct FastHasher(u64);
impl FastHasher {
    #[inline]
    fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}
impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            self.add(u64::from_le_bytes(bytes[..8].try_into().unwrap()));
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            self.add(u32::from_le_bytes(bytes[..4].try_into().unwrap()) as u64);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            self.add(b as u64);
        }
    }
    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.add(n as u64);
    }
    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.add(n as u64);
    }
}
type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;
type FastSet<T> = HashSet<T, BuildHasherDefault<FastHasher>>;

/// Verb phrases recognised between two capitalised entities, longest first
/// so "works at" wins over "works".
const RELATIONS: &[(&str, &str)] = &[
    ("is a member of", "member_of"),
    ("is part of", "part_of"),
    ("works at", "works_at"),
    ("works for", "works_for"),
    ("lives in", "lives_in"),
    ("studies at", "studies_at"),
    ("founded", "founded"),
    ("created", "created"),
    ("built", "built"),
    ("leads", "leads"),
    ("uses", "uses"),
    ("knows", "knows"),
    ("visited", "visited"),
    ("owns", "owns"),
    ("joined", "joined"),
    ("met", "met"),
    ("likes", "likes"),
    ("is a", "is_a"),
    ("is an", "is_a"),
];

/// Sorted for binary search (same set as before).
const SENTENCE_STARTERS: &[&str] = &[
    "A", "After", "Also", "An", "And", "As", "At", "Before", "But", "During", "Each", "Every",
    "Finally", "For", "He", "Here", "However", "I", "If", "In", "It", "Just", "Later",
    "Meanwhile", "Now", "On", "Once", "Recently", "She", "So", "Soon", "That", "The", "Then",
    "There", "They", "This", "Today", "Tomorrow", "We", "When", "While", "With", "Yesterday",
];

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Edge {
    from: String,
    relation: String,
    to: String,
}

#[derive(Debug, Default)]
struct Graph {
    nodes: BTreeSet<String>,
    edges: BTreeSet<Edge>,
}

impl Graph {
    fn add_edge(&mut self, from: &str, relation: &str, to: &str) {
        if from == to {
            return;
        }
        if !self.nodes.contains(from) {
            self.nodes.insert(from.to_string());
        }
        if !self.nodes.contains(to) {
            self.nodes.insert(to.to_string());
        }
        self.edges.insert(Edge {
            from: from.to_string(),
            relation: relation.to_string(),
            to: to.to_string(),
        });
    }

    fn neighbours(&self, entity: &str) -> Vec<(String, String, bool)> {
        // (relation, other, is_outgoing) — case-insensitive entity match.
        let mut out = Vec::new();
        for e in &self.edges {
            if e.from.eq_ignore_ascii_case(entity) {
                out.push((e.relation.clone(), e.to.clone(), true));
            } else if e.to.eq_ignore_ascii_case(entity) {
                out.push((e.relation.clone(), e.from.clone(), false));
            }
        }
        out
    }

    fn find_node(&self, entity: &str) -> Option<&String> {
        self.nodes
            .iter()
            .find(|n| n.eq_ignore_ascii_case(entity))
            .or_else(|| {
                let entity_lower = entity.to_lowercase();
                self.nodes.iter().find(|n| {
                    if n.is_ascii() && entity.is_ascii() {
                        // eq_ignore_ascii_case substring search, no copies.
                        !entity.is_empty()
                            && n.as_bytes().windows(entity.len()).any(|w| {
                                w.eq_ignore_ascii_case(entity.as_bytes())
                            })
                            || entity.is_empty()
                    } else {
                        n.to_lowercase().contains(&entity_lower)
                    }
                })
            })
    }

    /// Degree of every node in one pass over the edges. Keys are
    /// ASCII-lowercased names, matching `neighbours`' case-insensitive
    /// counting exactly (an edge whose endpoints differ only in ASCII
    /// case counts once, as the else-if there does). This replaces
    /// rescanning all edges per node (O(nodes * edges)).
    fn degrees(&self) -> FastMap<String, usize> {
        fn key(name: &str) -> String {
            name.bytes()
                .map(|b| b.to_ascii_lowercase() as char)
                .collect()
        }
        let mut out: FastMap<String, usize> = FastMap::default();
        out.reserve(self.nodes.len());
        for e in &self.edges {
            let from = key(&e.from);
            let to = key(&e.to);
            *out.entry(from.clone()).or_default() += 1;
            if to != from {
                *out.entry(to).or_default() += 1;
            }
        }
        out
    }

    fn degree_of(degrees: &FastMap<String, usize>, entity: &str) -> usize {
        // ASCII-lowercase key, as in `degrees`.
        let mut key = String::with_capacity(entity.len());
        key.extend(entity.bytes().map(|b| b.to_ascii_lowercase() as char));
        degrees.get(&key).copied().unwrap_or(0)
    }

    fn to_dot(&self) -> String {
        let mut s = String::with_capacity(64 + (self.nodes.len() + self.edges.len()) * 32);
        s.push_str("digraph knowledge {\n  rankdir=LR;\n  node [shape=box, style=rounded];\n");
        for n in &self.nodes {
            let _ = writeln!(s, "  \"{}\";", escape(n));
        }
        for e in &self.edges {
            let _ = writeln!(
                s,
                "  \"{}\" -> \"{}\" [label=\"{}\"];",
                escape(&e.from),
                escape(&e.to),
                escape(&e.relation)
            );
        }
        s.push_str("}\n");
        s
    }
}

fn escape(s: &str) -> Cow<'_, str> {
    if !s.contains(['\\', '"']) {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len() + 4);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            _ => out.push(c),
        }
    }
    Cow::Owned(out)
}

/// A word as it appears, with punctuation trimmed. Capitalised = starts
/// uppercase, has a lowercase letter or is an acronym (NASA, OS).
fn clean(word: &str) -> &str {
    word.trim_matches(|c: char| !c.is_alphanumeric())
}

fn is_entity_word(w: &str) -> bool {
    !w.is_empty()
        && w.chars().next().map_or(false, |c| c.is_uppercase())
        && SENTENCE_STARTERS.binary_search(&w).is_err()
        && w.chars().any(|c| c.is_alphabetic())
}

/// Maximal runs of capitalised words: "Ada Lovelace", "Devagentic OS".
/// A lone capitalised word at a sentence start is kept only if the same
/// word also appears capitalised mid-sentence elsewhere (proper noun test),
/// which stops "Yesterday ..." becoming an entity.
fn extract_entities(words: &[&str]) -> Vec<(usize, usize, String)> {
    // (word_start, word_end_exclusive, name) in word-index space.
    // Clean each word and classify it once, not on every revisit.
    let cleaned: Vec<&str> = words.iter().map(|w| clean(w)).collect();
    let entity: Vec<bool> = cleaned.iter().map(|w| is_entity_word(w)).collect();
    let mut mid_sentence_caps: FastSet<&str> = FastSet::default();
    for (i, &is_ent) in entity.iter().enumerate() {
        let sentence_start = i == 0 || words[i - 1].ends_with(['.', '!', '?']);
        if !sentence_start && is_ent {
            mid_sentence_caps.insert(cleaned[i]);
        }
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i < words.len() {
        if entity[i] {
            let start = i;
            let mut parts: Vec<&str> = Vec::new();
            while i < words.len() && entity[i] {
                parts.push(cleaned[i]);
                // "Devagentic OS. Venkat ..." — a run never crosses a
                // sentence/clause boundary into the next entity.
                let boundary = words[i].ends_with(['.', '!', '?', ',', ';', ':']);
                i += 1;
                if boundary {
                    break;
                }
            }
            let sentence_start = start == 0 || words[start - 1].ends_with(['.', '!', '?']);
            let trusted =
                parts.len() > 1 || !sentence_start || mid_sentence_caps.contains(parts[0]);
            if trusted {
                out.push((start, i, parts.join(" ")));
            }
        } else {
            i += 1;
        }
    }
    out
}

/// Find `EntityA <verb phrase> EntityB` triples (entities close together,
/// only the relation words between them).
fn extract(text: &str) -> Graph {
    let words: Vec<&str> = text.split_whitespace().collect();
    let entities = extract_entities(&words);
    let mut graph = Graph::default();
    // Repeated mentions (the common case in a long text) must not clone
    // names into the BTreeSets again: insert each node/edge once.
    let mut seen_nodes: FastSet<&str> = FastSet::default();
    for (_, _, name) in &entities {
        if seen_nodes.insert(name.as_str()) {
            graph.nodes.insert(name.clone());
        }
    }
    let mut seen_edges: FastSet<(&str, &str, &str)> = FastSet::default();
    let mut between = String::new();
    for pair in entities.windows(2) {
        let (_, a_end, a) = &pair[0];
        let (b_start, _, b) = &pair[1];
        if b_start <= a_end || b_start - a_end > 4 {
            continue;
        }
        // Lowercased gap words, built only for candidate pairs instead of
        // lowercasing every word in the text up front.
        between.clear();
        for (j, w) in words[*a_end..*b_start].iter().enumerate() {
            if j > 0 {
                between.push(' ');
            }
            between.extend(clean(w).chars().flat_map(|c| c.to_lowercase()));
        }
        // Longest relation phrase that appears in the gap.
        let mut best: Option<(&str, &str)> = None;
        for (phrase, label) in RELATIONS {
            let matched = between == *phrase
                || (between.starts_with(phrase)
                    && between[phrase.len()..].starts_with(' '));
            if matched && best.map_or(true, |(p, _)| phrase.len() > p.len()) {
                best = Some((phrase, label));
            }
        }
        if let Some((_, label)) = best {
            if seen_edges.insert((a.as_str(), label, b.as_str())) {
                graph.add_edge(a, label, b);
            }
        }
    }
    graph
}

const SAMPLE: &str = "Venkat founded Devagentic OS. Venkat lives in Muscat. \
Kaavyansh leads Design Team. Kaavyansh knows Venkat. \
Farhad Nishad built SubOS. Farhad Nishad is part of Devagentic OS. \
Shaan Barry joined Devagentic OS. Shaan Barry met Kaavyansh in Muscat. \
Venkat uses Rust. Devagentic OS uses Rust.";

fn print_graph(g: &Graph, degrees: &FastMap<String, usize>) {
    let mut by_degree: Vec<(&String, usize)> = g
        .nodes
        .iter()
        .map(|n| (n, Graph::degree_of(degrees, n)))
        .collect();
    // Stable sort: ties keep alphabetical (BTreeSet) order, as before.
    by_degree.sort_by_key(|(_, d)| std::cmp::Reverse(*d));
    let mut out = String::with_capacity(64 + (g.nodes.len() + g.edges.len()) * 40);
    let _ = writeln!(out, "Entities ({}):", g.nodes.len());
    for (n, d) in by_degree {
        let _ = writeln!(out, "  {n} (degree {d})");
    }
    let _ = writeln!(out, "Relations ({}):", g.edges.len());
    for e in &g.edges {
        let _ = writeln!(out, "  {} -[{}]-> {}", e.from, e.relation, e.to);
    }
    print!("{out}");
}

fn print_neighbours(g: &Graph, entity: &str) {
    match g.find_node(entity) {
        Some(node) => {
            println!("Neighbours of {node}:");
            let ns = g.neighbours(node);
            if ns.is_empty() {
                println!("  (isolated entity)");
            }
            for (rel, other, outgoing) in ns {
                if outgoing {
                    println!("  {node} -[{rel}]-> {other}");
                } else {
                    println!("  {other} -[{rel}]-> {node}");
                }
            }
        }
        None => println!("No entity matching \"{entity}\"."),
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "Usage: knowledge-graph-agent [--file PATH] [--query ENTITY] [--dot] [text...]\n\
             No text -> built-in sample. --dot prints Graphviz DOT instead of the listing."
        );
        return;
    }
    let mut text: Option<String> = None;
    let mut query: Option<String> = None;
    let mut dot = false;
    let mut rest: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dot" => dot = true,
            "--file" if i + 1 < args.len() => {
                text = fs::read_to_string(&args[i + 1]).ok();
                if text.is_none() {
                    eprintln!("Could not read {}", args[i + 1]);
                    return;
                }
                i += 1;
            }
            "--query" if i + 1 < args.len() => {
                query = Some(args[i + 1].clone());
                i += 1;
            }
            other => rest.push(other.to_string()),
        }
        i += 1;
    }
    let text = text
        .or_else(|| (!rest.is_empty()).then(|| rest.join(" ")))
        .unwrap_or_else(|| SAMPLE.to_string());
    let graph = extract(&text);

    if dot {
        print!("{}", graph.to_dot());
        return;
    }
    let degrees = graph.degrees();
    print_graph(&graph, &degrees);
    match query {
        Some(q) => {
            println!();
            print_neighbours(&graph, &q);
        }
        None => {
            // Demo query: the most connected entity.
            if let Some(top) = graph
                .nodes
                .iter()
                .max_by_key(|n| Graph::degree_of(&degrees, n))
            {
                println!();
                print_neighbours(&graph, top);
            }
            println!("\nTip: --query Venkat | --dot | --file notes.txt | \"Ada Lovelace built Analytical Engine.\"");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_entities_and_relations() {
        let g = extract("Ada Lovelace built Analytical Engine. Ada Lovelace knows Charles Babbage.");
        assert!(g.nodes.contains("Ada Lovelace"));
        assert!(g.edges.iter().any(|e| e.from == "Ada Lovelace"
            && e.relation == "built"
            && e.to == "Analytical Engine"));
        assert!(g.edges.iter().any(|e| e.relation == "knows"));
    }

    #[test]
    fn sentence_starters_are_not_entities() {
        let g = extract("Yesterday Venkat visited Muscat. The trip was short.");
        assert!(!g.nodes.contains("Yesterday"));
        assert!(!g.nodes.contains("The"));
        assert!(g.nodes.contains("Venkat") && g.nodes.contains("Muscat"));
    }

    #[test]
    fn neighbours_and_dot_export() {
        let g = extract(SAMPLE);
        let ns = g.neighbours("Venkat");
        assert!(ns.iter().any(|(r, o, out)| r == "founded" && o == "Devagentic OS" && *out));
        assert!(ns.iter().any(|(r, _, out)| r == "knows" && !out));
        let dot = g.to_dot();
        assert!(dot.starts_with("digraph knowledge {"));
        assert!(dot.contains("\"Venkat\" -> \"Devagentic OS\" [label=\"founded\"]"));
        assert_eq!(g.find_node("venkat").map(|s| s.as_str()), Some("Venkat"));
    }
}

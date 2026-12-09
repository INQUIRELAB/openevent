use std::path::Path;

fn field(line: &str, key: &str) -> Option<String> {
    let at = line.find(&format!(" {key} = \""))? + key.len() + 5;
    let mut out = String::new();
    let mut it = line[at..].chars();
    while let Some(c) = it.next() {
        match c {
            '"' => return Some(out),
            '\\' => match it.next()? {
                'n' => out.push('\n'),
                't' => out.push('\t'),
                c => out.push(c),
            },
            c => out.push(c),
        }
    }
    None
}

#[test]
fn today_evt3_plant_rows_find_their_text_exactly_once() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let rows = std::fs::read_to_string(root.join("crates/unievent-conformance/MUTATIONS.toml")).unwrap();
    let source = std::fs::read_to_string(root.join("crates/unievent-evt/src/evt3.rs")).unwrap();
    let mut checked = 0;
    let mut stale = vec![];
    for line in rows.lines().filter(|l| l.trim_start().starts_with('{') && l.contains("file = \"crates/unievent-evt/src/evt3.rs\"")) {
        let old = field(line, "old").expect("a plant row without old");
        checked += 1;
        if source.matches(old.as_str()).count() != 1 {
            stale.push((field(line, "test").unwrap_or_default(), old));
        }
    }
    assert!(checked > 10, "only {checked} EVT3 plant rows found");
    assert!(stale.is_empty(), "EVT3 plant rows whose old text is not in evt3.rs exactly once: {stale:?}");
}

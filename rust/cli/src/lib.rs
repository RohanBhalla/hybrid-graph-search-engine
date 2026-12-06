//! Small helpers shared by the command-line programs.

use std::collections::HashMap;

/// Parse `--key value` pairs.
pub fn args() -> HashMap<String, String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut m = HashMap::new();
    let mut i = 0;
    while i < a.len() {
        if let Some(k) = a[i].strip_prefix("--") {
            let v = a.get(i + 1).filter(|v| !v.starts_with("--")).cloned().unwrap_or_default();
            if !v.is_empty() {
                i += 1;
            }
            m.insert(k.to_string(), v);
        }
        i += 1;
    }
    m
}

pub fn need<'a>(m: &'a HashMap<String, String>, k: &str) -> &'a str {
    m.get(k).map(|s| s.as_str()).unwrap_or_else(|| {
        eprintln!("missing --{k}");
        std::process::exit(2)
    })
}

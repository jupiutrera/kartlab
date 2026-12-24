//! The Rust simulation against the Python one it was ported from.
//!
//! `golden/` has what the Python version did (the tag `python-final`); these tests replay it.
//! The tolerances only absorb rounding: the two versions add the same numbers in another order.

mod core;
mod files;

use std::path::Path;

use serde_json::Value;

fn golden(name: &str) -> Vec<Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/golden/{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn numbers(value: &Value) -> Vec<f64> {
    let list = value.as_array().unwrap();
    list.iter().map(|v| v.as_f64().unwrap()).collect()
}

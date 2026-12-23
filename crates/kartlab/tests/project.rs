//! Rules of the whole repository: what depends on what, and how the documents are written.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Every package of `Cargo.lock` with what it depends on.
fn locked() -> HashMap<String, Vec<String>> {
    let text = fs::read_to_string(repo().join("Cargo.lock")).unwrap();
    let mut packages: HashMap<String, Vec<String>> = HashMap::new();
    for block in text.split("[[package]]").skip(1) {
        let quoted = |line: &str| line.split('"').nth(1).unwrap_or_default().to_owned();
        let name = block.lines().find(|line| line.starts_with("name = "));
        let name = quoted(name.unwrap());
        let depends = block
            .lines()
            .skip_while(|line| *line != "dependencies = [")
            .skip(1)
            .take_while(|line| *line != "]")
            // "name" or "name version"
            .map(|line| quoted(line).split(' ').next().unwrap().to_owned());
        packages.entry(name).or_default().extend(depends);
    }
    packages
}

/// Everything `package` pulls in, directly or not.
fn pulled_by(package: &str) -> HashSet<String> {
    let packages = locked();
    let mut seen = HashSet::new();
    let mut waiting = vec![package.to_owned()];
    while let Some(next) = waiting.pop() {
        for dependency in &packages[&next] {
            if seen.insert(dependency.clone()) {
                waiting.push(dependency.clone());
            }
        }
    }
    seen
}

#[test]
fn the_simulation_and_the_training_never_depend_on_drawing_or_windows() {
    for package in ["kart-core", "kart-train"] {
        let pulled = pulled_by(package);
        for banned in ["kart-render", "kartlab", "winit", "softbuffer"] {
            assert!(!pulled.contains(banned), "{package} depends on {banned}");
        }
    }
    // The walk does find what is there.
    assert!(pulled_by("kartlab").contains("winit"));
}

#[test]
fn nothing_in_the_project_can_use_a_graphics_card() {
    const GPU: [&str; 22] = [
        "wgpu",
        "naga",
        "ash",
        "vulkano",
        "glow",
        "glutin",
        "gl",
        "gl_generator",
        "khronos-egl",
        "glium",
        "metal",
        "d3d12",
        "cuda",
        "cust",
        "rustacuda",
        "nvml-wrapper",
        "opencl3",
        "ocl",
        "tch",
        "torch-sys",
        "candle-core",
        "burn",
    ];
    let pulled = pulled_by("kartlab");
    let found: Vec<&str> = GPU
        .into_iter()
        .filter(|name| pulled.contains(*name) || locked().contains_key(*name))
        .collect();
    assert_eq!(found, [""; 0]);
    let manifest = fs::read_to_string(repo().join("crates/kartlab/Cargo.toml")).unwrap();
    let window = manifest
        .lines()
        .find(|line| line.starts_with("softbuffer"))
        .unwrap();
    assert!(window.contains("default-features = false"));
}

fn markdown(folder: &Path, found: &mut Vec<PathBuf>, deeper: bool) {
    for entry in fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() && deeper {
            markdown(&path, found, true);
        } else if path.extension().is_some_and(|extension| extension == "md") {
            found.push(path);
        }
    }
}

#[test]
fn every_document_is_utf8_without_a_byte_order_mark() {
    let mut documents = Vec::new();
    markdown(&repo(), &mut documents, false);
    markdown(&repo().join("docs"), &mut documents, true);
    assert!(documents.len() > 3);
    for path in documents {
        let bytes = fs::read(&path).unwrap();
        assert!(
            !bytes.starts_with(b"\xEF\xBB\xBF") && std::str::from_utf8(&bytes).is_ok(),
            "{}",
            path.display()
        );
    }
}

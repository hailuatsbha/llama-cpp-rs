//! GGML namespace transformation for Windows/MSVC coexistence.
//!
//! llama.cpp vendors its own GGML. When a second GGML-bearing static library
//! (whisper.cpp via `whisper-rs-sys`) is linked into the same executable, the
//! two GGML copies collide on identical external symbol names. Sharing one
//! GGML is not possible (backend ABI v2 vs v3), so this module renames every
//! ggml-owned external symbol of this crate's static libraries with the
//! `llama_` prefix, using `rust-objcopy --redefine-syms` and the committed
//! `ggml-namespace-map.txt`.
//!
//! See `GGML-NAMESPACE.md` for rationale, scope, provenance and the
//! fail-loud guarantees. All checks run BEFORE the Rust link step; a
//! successful final link is necessary but not sufficient.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const MAP_RAW: &str = include_str!("ggml-namespace-map.txt");
const PREFIX: &str = "llama_";
/// Library file stems whose *file names* also collide with whisper.cpp's
/// identically-named ggml libraries; they are renamed to `llama_<stem>.lib`.
const GGML_LIB_STEMS: [&str; 3] = ["ggml", "ggml-base", "ggml-cpu"];
/// Unprefixed C kernel families that collide between the two GGML copies.
const KERNEL_PREFIXES: [&str; 4] = ["quantize_", "dequantize_", "iq2xs_", "iq3xs_"];

#[derive(Clone)]
struct Rename {
    old: String,
    new: String,
}

fn renames() -> &'static [Rename] {
    static RENAMES: OnceLock<Vec<Rename>> = OnceLock::new();
    RENAMES.get_or_init(|| {
        MAP_RAW
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| {
                let mut tokens = line.split_whitespace();
                let old = tokens.next().expect("map line missing old name");
                let new = tokens.next().expect("map line missing new name");
                assert!(
                    tokens.next().is_none(),
                    "ggml-namespace-map.txt line has extra tokens: {line}"
                );
                assert!(
                    new.strip_prefix(PREFIX) == Some(old),
                    "ggml-namespace-map.txt line is not a pure '{PREFIX}' rename: {line}"
                );
                Rename {
                    old: old.to_string(),
                    new: new.to_string(),
                }
            })
            .collect()
    })
}

/// Entry point. No-op off `*-windows-msvc` (the coexistence constraint is a
/// Windows/MSVC one) and when `LLAMA_GGML_NAMESPACE_SKIP` is set (map
/// regeneration workflow, see GGML-NAMESPACE.md).
///
/// Handles all three on-disk states of `out/lib` across build-script reruns
/// (cmake's install step re-copies only changed archives):
/// fresh, fully transformed, and mixed (some archives re-installed fresh,
/// others still transformed).
pub fn transform(out_dir: &Path, target_triple: &str, extra_libs: &[PathBuf]) {
    if !target_triple.ends_with("-windows-msvc") {
        return;
    }
    if std::env::var_os("LLAMA_GGML_NAMESPACE_SKIP").is_some() {
        println!("cargo:warning=GGML namespace transformation skipped (LLAMA_GGML_NAMESPACE_SKIP)");
        return;
    }
    let libs_dir = out_dir.join("lib");

    // A fresh install of an original ggml-family archive makes any previous
    // transformed copy of it stale; it is regenerated below.
    for stem in GGML_LIB_STEMS {
        let original = libs_dir.join(format!("{stem}.lib"));
        let destination = libs_dir.join(format!("{PREFIX}{stem}.lib"));
        if original.is_file() && destination.is_file() {
            std::fs::remove_file(&destination).unwrap_or_else(|e| {
                panic!(
                    "failed to remove stale transformed archive {}: {e}",
                    destination.display()
                )
            });
        }
    }

    let mut candidates: Vec<PathBuf> = std::fs::read_dir(&libs_dir)
        .map(|entries| {
            entries
                .filter_map(|entry| entry.ok())
                .map(|entry| entry.path())
                .filter(|path| path.extension().and_then(|e| e.to_str()) == Some("lib"))
                .collect()
        })
        .unwrap_or_default();
    let wrapper = out_dir.join("llama_cpp_sys_2_common_wrapper.lib");
    if wrapper.is_file() {
        candidates.push(wrapper);
    }
    candidates.extend(extra_libs.iter().cloned());
    if candidates.is_empty() {
        println!(
            "cargo:warning=GGML namespace transformation: no static libraries found in {} (shared-library builds are out of scope)",
            libs_dir.display()
        );
        return;
    }

    let dumpbin = find_dumpbin();
    let libexe = find_lib_exe();
    let objcopy = find_rust_objcopy(target_triple);

    // ---- ENUMERATE (single dumpbin pass per library) ----------------------
    let mut pre_symbols: HashMap<PathBuf, BTreeSet<String>> = HashMap::new();
    for lib in &candidates {
        pre_symbols.insert(lib.clone(), symbols_of(&dumpbin, lib).into_iter().collect());
    }
    let pre_union: BTreeSet<String> = pre_symbols.values().flatten().cloned().collect();
    let (mapfile, renames) = write_map_file(out_dir, &pre_union);
    let map: HashMap<&str, &str> = renames
        .iter()
        .map(|r| (r.old.as_str(), r.new.as_str()))
        .collect();
    let all_targets: BTreeSet<&str> = renames.iter().map(|r| r.new.as_str()).collect();

    // ---- CLASSIFY STATE ---------------------------------------------------
    let union: BTreeSet<String> = pre_union;
    let olds_in_union: BTreeSet<&str> = renames
        .iter()
        .map(|r| r.old.as_str())
        .filter(|old| union.contains(*old))
        .collect();
    let targets_in_union: BTreeSet<&str> = all_targets
        .iter()
        .copied()
        .filter(|new| union.contains(*new))
        .collect();

    if olds_in_union.is_empty() {
        if targets_in_union == all_targets {
            // Fully transformed and cmake re-installed nothing fresh.
            println!("cargo:ggml_namespace=already-applied");
            return;
        }
        panic!(
            "GGML namespace: no map symbols present but the transformed state is incomplete \
             (missing {} of {} targets) — delete out/lib and rebuild",
            all_targets.len() - targets_in_union.len(),
            all_targets.len()
        );
    }
    if olds_in_union.len() != renames.len() {
        let missing: Vec<&str> = renames
            .iter()
            .map(|r| r.old.as_str())
            .filter(|old| !olds_in_union.contains(*old))
            .collect();
        panic!(
            "GGML namespace: {} of {} map symbols are absent from the built libraries \
             (pinned revision or feature configuration drift — regenerate \
             ggml-namespace-map.txt, see GGML-NAMESPACE.md). First missing: {:?}",
            missing.len(),
            renames.len(),
            &missing[..missing.len().min(20)]
        );
    }

    // ---- PREFLIGHT (fresh + neutral libraries only) -----------------------
    // Libraries already carrying targets were transformed by an earlier run
    // and verified then; their target symbols are expected, not collisions.
    let collision_universe: BTreeSet<String> = candidates
        .iter()
        .filter(|lib| !lib_has_targets(&pre_symbols[lib.as_path()], &all_targets))
        .flat_map(|lib| pre_symbols[lib.as_path()].iter().cloned())
        .collect();
    let collisions: Vec<&str> = all_targets
        .iter()
        .copied()
        .filter(|target| collision_universe.contains(*target))
        .collect();
    assert!(
        collisions.is_empty(),
        "GGML namespace: target names already exist in the built libraries: {:?}",
        &collisions[..collisions.len().min(20)]
    );

    // ---- TRANSFORM --------------------------------------------------------
    let work_root = out_dir.join("ggml-namespace-work");
    let _ = std::fs::remove_dir_all(&work_root);
    let mut transformed_from: Vec<(PathBuf, PathBuf)> = Vec::new(); // (pre, post) paths
    for lib in &candidates {
        if !lib_has_olds(&pre_symbols[lib.as_path()], &olds_in_union) {
            continue;
        }
        let stem = lib.file_stem().unwrap().to_str().unwrap().to_string();
        let (dest, remove_src) = if GGML_LIB_STEMS.contains(&stem.as_str()) {
            (libs_dir.join(format!("{PREFIX}{stem}.lib")), true)
        } else {
            (lib.clone(), false)
        };
        transform_archive(
            &libexe,
            &objcopy,
            &mapfile,
            lib,
            &dest,
            &work_root.join(&stem),
        );
        if remove_src {
            std::fs::remove_file(lib).unwrap_or_else(|e| {
                panic!(
                    "failed to remove transformed source archive {}: {e}",
                    lib.display()
                )
            });
        }
        transformed_from.push((lib.clone(), dest));
    }

    // ---- POST-VERIFY ------------------------------------------------------
    let mut post_by_lib: HashMap<PathBuf, BTreeSet<String>> = HashMap::new();
    for (_pre_path, post_path) in &transformed_from {
        post_by_lib.insert(
            post_path.clone(),
            symbols_of(&dumpbin, post_path).into_iter().collect(),
        );
    }
    for lib in &candidates {
        if transformed_from.iter().any(|(pre, _)| pre == lib) {
            continue;
        }
        post_by_lib.insert(lib.clone(), pre_symbols[lib.as_path()].clone());
    }
    // Per-library invariant: every transformed library's symbol set changed
    // exactly by the map.
    for (pre_path, post_path) in &transformed_from {
        let pre_set = &pre_symbols[pre_path];
        let post_set = &post_by_lib[post_path];
        let mut expected: BTreeSet<String> = BTreeSet::new();
        for sym in pre_set {
            expected.insert(
                map.get(sym.as_str())
                    .map(|new| new.to_string())
                    .unwrap_or_else(|| sym.clone()),
            );
        }
        let survivors: Vec<String> = expected.difference(post_set).cloned().collect();
        let unexpected: Vec<String> = post_set.difference(&expected).cloned().collect();
        assert!(
            survivors.is_empty() && unexpected.is_empty(),
            "GGML namespace: library {} symbol set deviated from the map.\n  survived (should be renamed): {:?}\n  unexpected: {:?}",
            post_path.display(),
            &survivors[..survivors.len().min(20)],
            &unexpected[..unexpected.len().min(20)]
        );
    }
    // Global invariant: no ggml-owned symbol family survives unmapped, and
    // every renamed target is present.
    let post_union: BTreeSet<String> = post_by_lib.values().flatten().cloned().collect();
    let survivors: Vec<String> = post_union
        .iter()
        .filter(|sym| {
            let s = sym.as_str();
            // ggml-owned families: C ggml_/gguf_ symbols, unprefixed quant
            // kernels, and any mangled symbol carrying a ggml/gguf name or
            // namespace marker (globals, lambdas, guards, string literals,
            // std instantiations over ggml types). Renamed targets are
            // exempt: a prefix rename preserves the original mangled text
            // inside the new name.
            let owned = s.starts_with("ggml_")
                || s.starts_with("gguf_")
                || s.contains("ggml_")
                || s.contains("gguf_")
                || s.contains("@ggml@")
                || s.contains("@gguf@")
                || KERNEL_PREFIXES.iter().any(|p| s.starts_with(p));
            owned && !all_targets.contains(s)
        })
        .cloned()
        .collect();
    assert!(
        survivors.is_empty(),
        "GGML namespace: ggml-owned symbols survived the transformation (map incomplete for this \
         configuration — regenerate ggml-namespace-map.txt): {:?}",
        &survivors[..survivors.len().min(20)]
    );
    let absent: Vec<&str> = all_targets
        .iter()
        .copied()
        .filter(|target| !post_union.contains(*target))
        .collect();
    assert!(
        absent.is_empty(),
        "GGML namespace: renamed targets missing after transformation: {:?}",
        &absent[..absent.len().min(20)]
    );
    println!("cargo:ggml_namespace=applied");
}

fn lib_has_olds(symbols: &BTreeSet<String>, olds: &BTreeSet<&str>) -> bool {
    symbols.iter().any(|sym| olds.contains(sym.as_str()))
}

fn lib_has_targets(symbols: &BTreeSet<String>, targets: &BTreeSet<&str>) -> bool {
    symbols.iter().any(|sym| targets.contains(sym.as_str()))
}

fn transform_archive(
    libexe: &Path,
    objcopy: &Path,
    mapfile: &Path,
    src: &Path,
    dest: &Path,
    work: &Path,
) {
    std::fs::create_dir_all(work).expect("failed to create transformation work dir");
    let members = archive_members(libexe, src);
    assert!(
        !members.is_empty(),
        "GGML namespace: no members listed in {}",
        src.display()
    );
    let mut renamed_objs: Vec<PathBuf> = Vec::with_capacity(members.len());
    for (idx, member) in members.iter().enumerate() {
        // lib.exe /EXTRACT requires the member name exactly as /LIST
        // reports it (backslash subdirectory paths) and writes the member
        // FLAT into the current directory by its basename — basenames can
        // repeat across subdirectories (e.g. ggml-cpu arch variants), so
        // each extraction is moved to a unique name before the next runs.
        let basename = member.rsplit('\\').next().unwrap_or(member);
        let flat = work.join(basename);
        run_tool(
            libexe,
            &[format!("/EXTRACT:{member}").as_str(), src.to_str().unwrap()],
            work,
            &format!("extract {member} from {}", src.display()),
        );
        assert!(flat.is_file(), "lib.exe did not extract {member}");
        let unique = work.join(format!("m{idx:04}_{basename}"));
        std::fs::rename(&flat, &unique)
            .unwrap_or_else(|e| panic!("failed to stage extracted member {member}: {e}"));
        let renamed = work.join(format!("m{idx:04}_{basename}.ns.obj"));
        run_tool(
            objcopy,
            &[
                "--redefine-syms",
                mapfile.to_str().unwrap(),
                unique.to_str().unwrap(),
                renamed.to_str().unwrap(),
            ],
            work,
            &format!("redefine symbols of {member}"),
        );
        renamed_objs.push(renamed);
    }
    let tmp = work.join("rebuilt.lib");
    let rsp = work.join("rebuild.rsp");
    let mut rsp_body = format!("/OUT:{}", tmp.display());
    for obj in &renamed_objs {
        rsp_body.push_str(&format!("\n\"{}\"", obj.display()));
    }
    std::fs::write(&rsp, rsp_body).expect("failed to write lib.exe response file");
    run_tool(
        libexe,
        &[format!("@{}", rsp.display()).as_str()],
        work,
        "rebuild archive",
    );
    assert!(tmp.is_file(), "lib.exe did not produce {}", tmp.display());
    if dest.exists() {
        std::fs::remove_file(dest).expect("failed to replace existing archive");
    }
    std::fs::rename(&tmp, dest).expect("failed to move rebuilt archive into place");
}

fn archive_members(libexe: &Path, lib: &Path) -> Vec<String> {
    let out = Command::new(libexe)
        .args(["/NOLOGO", "/LIST"])
        .arg(lib)
        .output()
        .unwrap_or_else(|e| panic!("failed to run lib.exe /LIST: {e}"));
    assert!(
        out.status.success(),
        "lib.exe /LIST failed for {}: {}",
        lib.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|line| line.trim())
        .filter(|line| {
            !line.is_empty() && !line.starts_with("Microsoft (R)") && !line.starts_with("Copyright")
        })
        .map(|line| line.to_string())
        .collect()
}

fn symbols_of(dumpbin: &Path, lib: &Path) -> Vec<String> {
    let out = Command::new(dumpbin)
        .arg("/SYMBOLS")
        .arg(lib)
        .output()
        .unwrap_or_else(|e| panic!("failed to run dumpbin: {e}"));
    assert!(
        out.status.success(),
        "dumpbin /SYMBOLS failed for {}: {}",
        lib.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    parse_external_symbols(&String::from_utf8_lossy(&out.stdout))
}

fn parse_external_symbols(dump: &str) -> Vec<String> {
    dump.lines()
        .filter_map(|line| {
            let bar = line.find('|')?;
            let (left, right) = line.split_at(bar);
            if !left.contains("External") {
                return None;
            }
            right
                .trim_start_matches('|')
                .split_whitespace()
                .next()
                .map(|s| s.to_string())
        })
        .collect()
}

fn run_tool(exe: &Path, args: &[&str], cwd: &Path, what: &str) {
    let status = Command::new(exe)
        .args(args)
        .current_dir(cwd)
        .status()
        .unwrap_or_else(|e| {
            panic!(
                "GGML namespace: failed to run {} for {what}: {e}",
                exe.display()
            )
        });
    assert!(
        status.success(),
        "GGML namespace: {what} failed ({})",
        exe.display()
    );
}

/// MSVC mangles lambda closures with a per-compilation content hash
/// (`<lambda_<hex>>`), so their symbol names are NOT stable across builds
/// and cannot be pinned in the committed map. Every external symbol
/// carrying the marker is renamed by rule instead: enumerated from the
/// pre-transformation symbol tables of THIS build and prefixed like the
/// mapped families, so llama-side lambdas never fold against whisper's.
fn volatile_symbol(symbol: &str) -> bool {
    symbol.contains("<lambda_")
}

fn write_map_file(out_dir: &Path, pre_union: &BTreeSet<String>) -> (PathBuf, Vec<Rename>) {
    let mut entries: Vec<Rename> = renames().to_vec();
    for sym in pre_union {
        if volatile_symbol(sym) && !sym.starts_with(PREFIX) {
            entries.push(Rename {
                old: sym.clone(),
                new: format!("{PREFIX}{sym}"),
            });
        }
    }
    let path = out_dir.join("ggml-namespace-map.txt");
    let mut body = String::new();
    for entry in &entries {
        body.push_str(&entry.old);
        body.push(' ');
        body.push_str(&entry.new);
        body.push('\n');
    }
    std::fs::write(&path, body).expect("failed to write ggml-namespace map file");
    (path, entries)
}

fn find_dumpbin() -> PathBuf {
    // dumpbin.exe ships next to lib.exe in the MSVC bin directory.
    find_lib_exe().with_file_name("dumpbin.exe")
}

fn find_lib_exe() -> PathBuf {
    let cl = cc::Build::new().get_compiler().path().to_path_buf();
    let libexe = cl
        .parent()
        .expect("compiler path has no parent")
        .join("lib.exe");
    assert!(
        libexe.is_file(),
        "GGML namespace: lib.exe not found next to {:?} — build without the MSVC environment?",
        cl
    );
    libexe
}

fn find_rust_objcopy(target_triple: &str) -> PathBuf {
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let out = Command::new(&rustc)
        .args(["--print", "sysroot"])
        .output()
        .unwrap_or_else(|e| panic!("GGML namespace: failed to query rustc sysroot: {e}"));
    let sysroot = PathBuf::from(
        String::from_utf8(out.stdout)
            .expect("rustc sysroot not UTF-8")
            .trim(),
    );
    let objcopy = sysroot
        .join("lib")
        .join("rustlib")
        .join(target_triple)
        .join("bin")
        .join("rust-objcopy.exe");
    assert!(
        objcopy.is_file(),
        "GGML namespace: rust-objcopy.exe not found at {} — it ships with every rustup toolchain",
        objcopy.display()
    );
    objcopy
}

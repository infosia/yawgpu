use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::PathBuf;

const OBJECT_HANDLES: &[&str] = &[
    "Adapter",
    "BindGroup",
    "BindGroupLayout",
    "Buffer",
    "CommandBuffer",
    "CommandEncoder",
    "ComputePassEncoder",
    "ComputePipeline",
    "Device",
    "ExternalTexture",
    "Instance",
    "PipelineLayout",
    "QuerySet",
    "Queue",
    "RenderBundle",
    "RenderBundleEncoder",
    "RenderPassEncoder",
    "RenderPipeline",
    "Sampler",
    "ShaderModule",
    "Surface",
    "Texture",
    "TextureView",
];

fn is_identifier(text: &str) -> bool {
    text.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && text.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn parse_integer_macro(body: &str) -> Option<(&str, &str)> {
    let inner = body.strip_prefix('(')?.strip_suffix(')')?.trim();
    // MSVC's <stdint.h> defines UINT32_MAX as `0xffffffffui32`, which bindgen
    // cannot evaluate, so without this the constant is silently absent on
    // Windows MSVC targets.
    if inner == "UINT32_MAX" {
        return Some(("u32", "u32::MAX"));
    }
    if let Some(cast) = inner.strip_prefix('(') {
        let (ty, value) = cast.split_once(')')?;
        let ty = ty.trim();
        let value = value.trim().strip_suffix('u')?;
        let hex = value.strip_prefix("0x")?;
        return (is_identifier(ty)
            && !hex.is_empty()
            && hex.bytes().all(|b| b.is_ascii_hexdigit()))
        .then_some((ty, value));
    }

    let decimal = inner
        .strip_prefix("UINT32_C")?
        .trim_start()
        .strip_prefix('(')?
        .strip_suffix(')')?
        .trim();
    (!decimal.is_empty() && decimal.bytes().all(|b| b.is_ascii_digit())).then_some(("u32", decimal))
}

fn add_header_macros(mut builder: bindgen::Builder, headers: [&str; 2]) -> bindgen::Builder {
    // These constants already have Rust definitions in the builder.
    let mut names = HashSet::from([
        "WGPU_WHOLE_MAP_SIZE",
        "WGPU_WHOLE_SIZE",
        "WGPU_LIMIT_U64_UNDEFINED",
        "WGPU_STRLEN",
    ]);
    let sources = headers.map(|header| {
        fs::read_to_string(header).unwrap_or_else(|err| panic!("failed to read {header}: {err}"))
    });
    for (header, source) in headers.into_iter().zip(&sources) {
        for (index, line) in source.lines().enumerate() {
            let Some(definition) = line
                .trim_start()
                .strip_prefix('#')
                .and_then(|directive| directive.trim_start().strip_prefix("define"))
                .filter(|rest| rest.starts_with(char::is_whitespace))
            else {
                continue;
            };
            let Some((name, body)) = definition.trim_start().split_once(char::is_whitespace) else {
                continue;
            };
            if !name.starts_with("WGPU") {
                continue;
            }

            let body = body.trim();
            let is_cast = body
                .strip_prefix('(')
                .is_some_and(|inner| inner.trim_start().starts_with('('));
            let uses_uint32_c = body
                .split("UINT32_C")
                .skip(1)
                .any(|tail| tail.trim_start().starts_with('('));
            let uses_uint32_max = body.contains("UINT32_MAX");
            if !(is_cast || uses_uint32_c || uses_uint32_max) {
                continue;
            }

            let Some((ty, value)) = parse_integer_macro(body).filter(|_| is_identifier(name))
            else {
                panic!("{header}:{}: unsupported WGPU macro: {line}", index + 1);
            };
            if !names.insert(name) {
                panic!("{header}:{}: duplicate WGPU macro: {line}", index + 1);
            }
            builder = builder
                .blocklist_item(name)
                .raw_line(format!("pub const {name}: {ty} = {value};"));
        }
    }
    builder
}

fn main() {
    let webgpu_header = "ffi/webgpu-headers/webgpu.h";
    let header = "ffi/webgpu-headers/yawgpu.h";
    println!("cargo:rerun-if-changed={webgpu_header}");
    println!("cargo:rerun-if-changed={header}");

    // Give the cdylib an `@rpath`-relative install name on Apple targets. Cargo's
    // macOS default records the absolute build-tree path of `libyawgpu.dylib` as
    // its LC_ID_DYLIB, which every consumer then hard-codes — so the binary only
    // runs on the build machine. `@rpath/libyawgpu.dylib` lets each consumer
    // resolve it via its own LC_RPATH instead. This must live in yawgpu's OWN
    // build script: `cargo:rustc-*link-arg` from a dependency's build script does
    // not propagate to a dependent's link. Detect the *target* vendor via
    // CARGO_CFG_TARGET_VENDOR, never `cfg!(target_vendor)` (which is the host).
    if env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple") {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libyawgpu.dylib");
    } else if env::var("CARGO_CFG_TARGET_FAMILY").as_deref() == Ok("unix") {
        // DT_RUNPATH is not transitive, so a consumer's own RUNPATH cannot
        // resolve the cdylib's NEEDED libtint_shim.so.
        println!("cargo:rustc-cdylib-link-arg=-Wl,-rpath,$ORIGIN");
    }

    let mut builder = bindgen::Builder::default()
        .header(header)
        .allowlist_item("WGPU.*")
        .allowlist_item("wgpu.*")
        .prepend_enum_name(false)
        .size_t_is_usize(true)
        .ignore_functions()
        // bindgen evaluates these SIZE_MAX/UINT64_MAX macros as `i32 = -1`
        // or drops them on some targets. Pin the Rust-side types explicitly.
        .blocklist_item("WGPU_WHOLE_MAP_SIZE")
        .blocklist_item("WGPU_WHOLE_SIZE")
        .blocklist_item("WGPU_LIMIT_U64_UNDEFINED")
        .blocklist_item("WGPU_STRLEN")
        .raw_line("pub const WGPU_WHOLE_MAP_SIZE: usize = usize::MAX;")
        .raw_line("pub const WGPU_WHOLE_SIZE: u64 = u64::MAX;")
        .raw_line("pub const WGPU_LIMIT_U64_UNDEFINED: u64 = u64::MAX;")
        .raw_line("pub const WGPU_STRLEN: usize = usize::MAX;");

    builder = add_header_macros(builder, [webgpu_header, header]);

    for handle in OBJECT_HANDLES {
        let wgpu_name = format!("WGPU{handle}");
        builder = builder.blocklist_type(&wgpu_name).raw_line(format!(
            "pub type {wgpu_name} = *const crate::{wgpu_name}Impl;"
        ));
    }

    let out_path = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR is set by Cargo"));
    builder
        .generate()
        .expect("failed to generate WebGPU bindings")
        .write_to_file(out_path.join("bindings.rs"))
        .expect("failed to write WebGPU bindings");
}

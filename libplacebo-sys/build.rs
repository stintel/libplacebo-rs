use std::{env, fs, path::PathBuf};

fn main() {
    let library = pkg_config::Config::new()
        .atleast_version("7.351")
        .probe("libplacebo")
        .expect("libplacebo >= 7.351 development files required");
    let vulkan = pkg_config::Config::new()
        .probe("vulkan")
        .expect("Vulkan development files required");
    let mut builder = bindgen::Builder::default()
        .header("data/placebo.h")
        .allowlist_function("pl_.*")
        .allowlist_function("vkWaitSemaphores|vkGetPhysicalDeviceProperties2")
        .allowlist_type("VkPhysicalDeviceDrmPropertiesEXT")
        .allowlist_type("pl_.*")
        .allowlist_var("PL_.*|VK_.*|pl_.*")
        .prepend_enum_name(false)
        .derive_default(true)
        .generate_comments(false)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()));
    for path in library
        .include_paths
        .iter()
        .chain(vulkan.include_paths.iter())
    {
        builder = builder.clang_arg(format!("-I{}", path.display()));
    }
    let bindings = builder.generate().expect("generate libplacebo bindings");
    let output = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    bindings
        .write_to_file(output.join("placebo.rs"))
        .expect("write bindings");
    let api = library
        .version
        .split('.')
        .nth(1)
        .expect("libplacebo API version");
    fs::write(
        output.join("aliases.rs"),
        format!("pub use pl_log_create_{api} as pl_log_create;\n"),
    )
    .expect("write versioned log constructor alias");
}

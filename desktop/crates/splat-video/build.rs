fn main() {
    println!("cargo:rerun-if-changed=src/avf_writer.m");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        compile_avf_writer();
    }
}

#[cfg(target_os = "macos")]
fn compile_avf_writer() {
    cc::Build::new()
        .file("src/avf_writer.m")
        .flag("-fobjc-arc")
        .warnings(true)
        .compile("splat_avf_writer");

    println!("cargo:rustc-link-lib=framework=AVFoundation");
    println!("cargo:rustc-link-lib=framework=CoreMedia");
    println!("cargo:rustc-link-lib=framework=CoreVideo");
    println!("cargo:rustc-link-lib=framework=Foundation");
}

#[cfg(not(target_os = "macos"))]
fn compile_avf_writer() {
    panic!("building splat-video for macOS requires a macOS host with AVFoundation SDK");
}

fn main() {
    println!("cargo:rerun-if-changed=src/macos_image.m");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        compile_macos_image();
    }
}

#[cfg(target_os = "macos")]
fn compile_macos_image() {
    cc::Build::new()
        .file("src/macos_image.m")
        .flag("-fobjc-arc")
        .warnings(true)
        .compile("splat_macos_image");

    println!("cargo:rustc-link-lib=framework=ImageIO");
    println!("cargo:rustc-link-lib=framework=CoreGraphics");
    println!("cargo:rustc-link-lib=framework=CoreFoundation");
    println!("cargo:rustc-link-lib=framework=Foundation");
}

#[cfg(not(target_os = "macos"))]
fn compile_macos_image() {
    panic!("building splat-core for macOS requires a macOS host with ImageIO SDK");
}

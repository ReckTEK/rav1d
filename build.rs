#![deny(clippy::all)]

#[cfg(feature = "asm")]
#[path = "src/asm_tables.rs"]
mod asm_tables;

#[cfg(feature = "asm")]
mod asm {
    use std::collections::HashSet;
    use std::env;
    use std::fmt::Display;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::str::FromStr;

    /// The prefix of every symbol the assembly defines or looks up (`rav1d_asm_cdef_filter_...`, `rav1d_asm_mc_subpel_filters`).
    /// It is not `dav1d`, so a library that holds this decoder never defines a name a C dav1d beside it also defines.
    /// The Rust side spells the same prefix in `src/include/common/bitdepth.rs` and at each `decl_fn!` and `extern` block.
    const ASM_PREFIX: &str = "rav1d_asm";

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Arch {
        X86(ArchX86),
        Arm(ArchArm),
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ArchX86 {
        X86_32,
        X86_64,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ArchArm {
        Arm32,
        Arm64,
    }

    impl FromStr for Arch {
        type Err = String;

        fn from_str(arch: &str) -> Result<Self, Self::Err> {
            Ok(match arch {
                "x86" => Self::X86(ArchX86::X86_32),
                "x86_64" => Self::X86(ArchX86::X86_64),
                "arm" => Self::Arm(ArchArm::Arm32),
                "aarch64" => Self::Arm(ArchArm::Arm64),
                _ => return Err(format!("unexpected arch: {arch}")),
            })
        }
    }

    struct Define {
        name: &'static str,
        value: String,
    }

    impl Define {
        pub fn new(name: &'static str, value: impl Display) -> Self {
            Self {
                name,
                value: value.to_string(),
            }
        }

        pub fn bool(name: &'static str, value: bool) -> Self {
            Self::new(name, value as u8)
        }
    }


    /// Assembles each file with the pinned `nasm` that `rb` names in `RECKTEK_NASM`. A build without that variable fails:
    /// a `nasm` found on the machine is never used. No debug information, so the objects do not carry paths.
    fn nasm_objects(out_dir: &Path, os: &str, arch: Arch, files: Vec<PathBuf>) -> Vec<PathBuf> {
        println!("cargo:rerun-if-env-changed=RECKTEK_NASM");
        let nasm = env::var_os("RECKTEK_NASM").filter(|value| !value.is_empty()).unwrap_or_else(|| {
            panic!(
                "RECKTEK_NASM is not set: the assembly is built by the pinned nasm of recktek-builds (docs/toolchains.md), whose environment `rb.ps1 tools` sets up; a nasm found on the machine is not used"
            )
        });
        let format = match (os, arch) {
            ("windows", Arch::X86(ArchX86::X86_64)) => "win64",
            ("windows", _) => "win32",
            ("macos" | "ios", Arch::X86(ArchX86::X86_64)) => "macho64",
            ("macos" | "ios", _) => "macho32",
            (_, Arch::X86(ArchX86::X86_64)) => "elf64",
            _ => "elf32",
        };
        let mut objects = Vec::new();
        for file in files {
            let stem = file.file_stem().unwrap().to_str().unwrap().to_owned();
            let object = out_dir.join(format!("{stem}.o"));
            let output = Command::new(&nasm)
                .arg("-f")
                .arg(format)
                .arg(format!("-I{}/", out_dir.to_str().unwrap()))
                .arg("-Isrc/")
                .arg("-o")
                .arg(&object)
                .arg(&file)
                .output()
                .unwrap_or_else(|e| panic!("cannot run the pinned nasm {nasm:?}: {e}"));
            if !output.status.success() {
                panic!(
                    "nasm failed on {}:\n{}{}",
                    file.display(),
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            objects.push(object);
        }
        objects
    }

    /// The bytes of a table whose elements are plain integers.
    fn table_bytes<T>(table: &T) -> Vec<u8> {
        // SAFETY: `table` is an array of integers, which has no padding, and a byte slice may alias it for reading.
        unsafe { std::slice::from_raw_parts((table as *const T).cast::<u8>(), std::mem::size_of::<T>()) }.to_vec()
    }

    /// Every table the assembly looks up, by the name after the `rav1d_asm_` prefix.
    fn tables(arch: Arch) -> Vec<(&'static str, Vec<u8>)> {
        use crate::asm_tables::*;
        let x86 = matches!(arch, Arch::X86(..));
        vec![
            ("sgr_x_by_x", table_bytes(&SGR_X_BY_X)),
            ("mc_subpel_filters", table_bytes(&MC_SUBPEL_FILTERS)),
            ("mc_warp_filter", table_bytes(&MC_WARP_FILTER)),
            ("resize_filter", table_bytes(&RESIZE_FILTER)),
            ("sm_weights", table_bytes(&SM_WEIGHTS)),
            ("dr_intra_derivative", table_bytes(&DR_INTRA_DERIVATIVE)),
            ("filter_intra_taps", table_bytes(&filter_intra_taps(x86))),
            ("obmc_masks", table_bytes(&OBMC_MASKS)),
            ("gaussian_sequence", table_bytes(&GAUSSIAN_SEQUENCE)),
        ]
    }

    /// The source of the object that defines the tables: nasm on x86, GNU assembler syntax on Arm. Little-endian, 64-byte aligned.
    fn table_source(arch: Arch, os: &str, vendor: &str) -> String {
        let underscore = if vendor == "apple" || (os == "windows" && matches!(arch, Arch::X86(ArchX86::X86_32))) {
            "_"
        } else {
            ""
        };
        let mut out = String::new();
        match arch {
            Arch::X86(..) => {
                out.push_str("default rel
");
                out.push_str(match os {
                    "windows" => "section .rdata align=64
",
                    "macos" | "ios" => "section __DATA,__const align=64
",
                    _ => "section .rodata align=64
",
                });
            }
            Arch::Arm(..) => {
                out.push_str(if vendor == "apple" { ".const_data
" } else { ".section .rodata
" });
            }
        }
        for (name, bytes) in tables(arch) {
            let symbol = format!("{underscore}{ASM_PREFIX}_{name}");
            match arch {
                Arch::X86(..) => out.push_str(&format!("align 64
global {symbol}
{symbol}:
")),
                Arch::Arm(..) => out.push_str(&format!(".balign 64
.globl {symbol}
{symbol}:
")),
            }
            let directive = if matches!(arch, Arch::X86(..)) { "db" } else { ".byte" };
            for line in bytes.chunks(32) {
                let values = line.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
                out.push_str(&format!("    {directive} {values}
"));
            }
        }
        if matches!(arch, Arch::X86(..)) && !matches!(os, "windows" | "macos" | "ios") {
            out.push_str("section .note.GNU-stack noalloc noexec nowrite progbits
");
        }
        out
    }

    pub fn main() {
        let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

        let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
        let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
        let vendor = env::var("CARGO_CFG_TARGET_VENDOR").unwrap();
        let pointer_width = env::var("CARGO_CFG_TARGET_POINTER_WIDTH").unwrap();
        let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap();

        // Nothing to do on unknown architectures
        let Ok(arch) = arch.parse::<Arch>() else {
            return;
        };
        let os = os.as_str();
        let vendor = vendor.as_str();
        let pointer_width = pointer_width.as_str();
        let features = features.split(',').collect::<HashSet<_>>();

        let mut defines = Vec::new();
        let mut define = |define: Define| {
            defines.push(define);
        };

        define(Define::bool("CONFIG_ASM", true));
        define(Define::bool("CONFIG_LOG", true)); // TODO(kkysen) should be configurable

        if vendor == "apple" || (os == "windows" && matches!(arch, Arch::X86(ArchX86::X86_32))) {
            define(Define::bool("PREFIX", true));
        }

        if matches!(arch, Arch::X86(..)) {
            define(Define::new("private_prefix", ASM_PREFIX));
        }
        if matches!(arch, Arch::Arm(..)) {
            define(Define::new("PRIVATE_PREFIX", format!("{ASM_PREFIX}_")));
        }

        if let Arch::X86(arch) = arch {
            define(Define::bool("ARCH_X86_32", arch == ArchX86::X86_32));
            define(Define::bool("ARCH_X86_64", arch == ArchX86::X86_64));
        }
        if let Arch::Arm(arch) = arch {
            define(Define::bool("ARCH_ARM", arch == ArchArm::Arm32));
            define(Define::bool("ARCH_AARCH64", arch == ArchArm::Arm64));

            if arch == ArchArm::Arm64 {
                define(Define::bool(
                    "HAVE_DOTPROD",
                    cfg!(feature = "asm_arm64_dotprod"),
                ));
                define(Define::bool("HAVE_I8MM", cfg!(feature = "asm_arm64_i8mm")));
                define(Define::bool("HAVE_SVE2", cfg!(feature = "asm_arm64_sve2")));
            }
        }

        if let Arch::X86(arch) = arch {
            let stack_alignment = if arch == ArchX86::X86_64 || os == "linux" || vendor == "apple" {
                16
            } else {
                4
            };
            define(Define::new("STACK_ALIGNMENT", stack_alignment));
        }

        if matches!(arch, Arch::X86(..)) {
            define(Define::bool("PIC", true));

            // Convert SSE asm into (128-bit) AVX when compiler flags are set to use AVX instructions.
            // Note that this checks compile-time CPU features, not runtime features,
            // but that does seem to be what `dav1d` does, too.
            define(Define::bool("FORCE_VEX_ENCODING", features.contains("avx")));
        }

        let use_nasm = match arch {
            Arch::X86(..) => true,
            Arch::Arm(..) => false,
        };

        let define_prefix = if use_nasm { "%" } else { " #" };

        let config_lines = defines
            .iter()
            .map(|Define { name, value }| format!("{define_prefix}define {name} {value}"))
            .collect::<Vec<_>>();

        let config_contents = config_lines.join("\n");
        let config_file_name = if use_nasm { "config.asm" } else { "config.h" };
        let config_path = out_dir.join(config_file_name);
        fs::write(&config_path, &config_contents).unwrap();

        // Note that avx* is never (at runtime) supported on x86.
        let x86_generic = &["cdef_sse", "itx_sse", "msac", "pal", "refmvs"][..];
        let x86_64_generic = &["cdef_avx2", "itx_avx2", "itx_avx512"][..];
        let x86_bpc8 = &[
            "filmgrain_sse",
            "ipred_sse",
            "loopfilter_sse",
            "looprestoration_sse",
            "mc_sse",
        ][..];
        let x86_64_bpc8 = &[
            "cdef_avx512",
            "filmgrain_avx2",
            "filmgrain_avx512",
            "ipred_avx2",
            "ipred_avx512",
            "loopfilter_avx2",
            "loopfilter_avx512",
            "looprestoration_avx2",
            "looprestoration_avx512",
            "mc_avx2",
            "mc_avx512",
        ][..];
        let x86_bpc16 = &[
            "cdef16_sse",
            "filmgrain16_sse",
            "ipred16_sse",
            "itx16_sse",
            "loopfilter16_sse",
            "looprestoration16_sse",
            "mc16_sse",
            // TODO(kkysen) avx2 shouldn't be in x86,
            // but a const used in sse is defined in avx2 (a bug).
            "ipred16_avx2",
        ][..];
        let x86_64_bpc16 = &[
            "cdef16_avx2",
            "cdef16_avx512",
            "filmgrain16_avx2",
            "filmgrain16_avx512",
            // TODO(kkysen) avx2 should only be in x86_64,
            // but a const used in sse is defined in avx2 (a bug).
            // "ipred16_avx2",
            "ipred16_avx512",
            "itx16_avx2",
            "itx16_avx512",
            "loopfilter16_avx2",
            "loopfilter16_avx512",
            "looprestoration16_avx2",
            "looprestoration16_avx512",
            "mc16_avx2",
            "mc16_avx512",
        ][..];

        let arm_generic = &["itx", "msac", "refmvs", "looprestoration_common"][..];
        let arm_dotprod = &["mc_dotprod"][..];
        let arm_sve_bpc16 = &["mc16_sve"][..];
        let arm_bpc8 = &[
            "cdef",
            "filmgrain",
            "ipred",
            "loopfilter",
            "looprestoration",
            "mc",
        ][..];
        let arm_bpc16 = &[
            "cdef16",
            "filmgrain16",
            "ipred16",
            "itx16",
            "loopfilter16",
            "looprestoration16",
            "mc16",
        ][..];

        let x86_all = &[
            x86_generic,
            #[cfg(feature = "bitdepth_8")]
            x86_bpc8,
            #[cfg(feature = "bitdepth_16")]
            x86_bpc16,
        ][..];
        let x86_64_all = &[
            x86_generic,
            x86_64_generic,
            #[cfg(feature = "bitdepth_8")]
            x86_bpc8,
            #[cfg(feature = "bitdepth_8")]
            x86_64_bpc8,
            #[cfg(feature = "bitdepth_16")]
            x86_bpc16,
            #[cfg(feature = "bitdepth_16")]
            x86_64_bpc16,
        ][..];
        let arm_all = &[
            arm_generic,
            #[cfg(feature = "bitdepth_8")]
            arm_bpc8,
            #[cfg(feature = "bitdepth_16")]
            arm_bpc16,
        ][..];
        let arm64_all = &[
            arm_generic,
            arm_dotprod,
            #[cfg(feature = "bitdepth_16")]
            arm_sve_bpc16,
            #[cfg(feature = "bitdepth_8")]
            arm_bpc8,
            #[cfg(feature = "bitdepth_16")]
            arm_bpc16,
        ][..];

        let asm_file_names = match arch {
            Arch::X86(ArchX86::X86_32) => x86_all,
            Arch::X86(ArchX86::X86_64) => x86_64_all,
            Arch::Arm(ArchArm::Arm32) => arm_all,
            Arch::Arm(ArchArm::Arm64) => arm64_all,
        };

        let asm_file_dir = match arch {
            Arch::X86(..) => ["x86", "."],
            Arch::Arm(..) => ["arm", pointer_width],
        };
        let asm_extension = if use_nasm { "asm" } else { "S" };

        let asm_file_paths = asm_file_names.iter().flat_map(|a| *a).map(|file_name| {
            let mut path = [&["src"], &asm_file_dir[..], &[file_name]]
                .into_iter()
                .flatten()
                .collect::<PathBuf>();
            path.set_extension(asm_extension);
            println!("cargo:rerun-if-changed={}", path.to_str().unwrap());
            path
        });
        // The tables the assembly looks up by name come from the same numbers the decoder uses (`src/asm_tables.rs`), in an object of
        // their own: Rust exports no symbol for them, so a library built from this crate exports none of them either.
        println!("cargo:rerun-if-changed=src/asm_tables.rs");
        let tables = out_dir.join(if use_nasm { "rav1d_tables.asm" } else { "rav1d_tables.S" });
        fs::write(&tables, table_source(arch, os, vendor)).unwrap();
        let asm_file_paths = asm_file_paths.chain(std::iter::once(tables));

        let rav1dasm = "rav1dasm";

        if use_nasm {
            let objects = nasm_objects(&out_dir, os, arch, asm_file_paths.collect());
            // cc is better at finding the correct archiver
            let mut cc = cc::Build::new();
            for o in objects {
                cc.object(o);
            }
            cc.compile(rav1dasm);
        } else {
            let mut cc = cc::Build::new();
            if arch == Arch::Arm(ArchArm::Arm64) {
                if cfg!(feature = "asm_arm64_sve2") {
                    cc.flag("-march=armv8.6-a+sve2")
                } else {
                    cc.flag("-march=armv8.6-a")
                };
            }
            cc.files(asm_file_paths)
                .include(".")
                .include(&out_dir)
                .debug(cfg!(debug_assertions))
                .compile(rav1dasm);
        }

        println!("cargo:rustc-link-lib=static={rav1dasm}");
    }
}

fn main() {
    #[cfg(feature = "asm")]
    {
        asm::main();
    }
}

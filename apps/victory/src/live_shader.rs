//! `victory live-shader`: translates shader containers with this build's translator and puts
//! the translations in the override folder of a running title (`VICTORY_SHADER_OVERRIDE`,
//! the GPU crate's `pipeline::live`), which uses them from its next draw on. A change of the
//! translator is then seen in the scene on screen after a build of this tool alone, with no
//! restart of the title.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

/// The hash and stage of a container saved by `VICTORY_SHADER_SAVE` (`<hash>.<stage>.cdxil`).
fn named(path: &Path) -> Option<(&str, &str)> {
    let name = path.file_name()?.to_str()?.strip_suffix(".cdxil")?;
    let (hash, stage) = name.split_once('.')?;
    (hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) && ["vertex", "pixel", "mesh", "compute"].contains(&stage))
        .then_some((hash, stage))
}

pub fn run(containers: Vec<PathBuf>, to: &Path) -> Result<()> {
    if containers.is_empty() {
        bail!("no container given: pass the `<hash>.<stage>.cdxil` files a run with VICTORY_SHADER_SAVE=<folder> saved");
    }
    std::fs::create_dir_all(to).with_context(|| format!("making {}", to.display()))?;
    let mut failed = 0;
    for path in &containers {
        let Some((hash, stage)) = named(path) else {
            eprintln!("{}: not named `<16-digit hash>.<stage>.cdxil` as VICTORY_SHADER_SAVE names them; left out", path.display());
            failed += 1;
            continue;
        };
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let real = &blake3::hash(&bytes).to_hex()[..16];
        if !real.eq_ignore_ascii_case(hash) {
            eprintln!("{}: its content hashes to {real}, not {hash}; left out", path.display());
            failed += 1;
            continue;
        }
        match victory_hle::modules::d3d12x::live_translation(&bytes) {
            Ok(encoded) => {
                // Written beside, then renamed: the running title never reads half a file.
                let out = to.join(format!("{hash}.{stage}.host"));
                let tmp = to.join(format!("{hash}.{stage}.host.part"));
                std::fs::write(&tmp, &encoded).with_context(|| format!("writing {}", tmp.display()))?;
                std::fs::rename(&tmp, &out).with_context(|| format!("renaming to {}", out.display()))?;
                println!("{hash} {stage}: {} bytes -> {}", encoded.len(), out.display());
            }
            Err(e) => {
                eprintln!("{hash} {stage}: does not translate: {e}");
                failed += 1;
            }
        }
    }
    if failed > 0 {
        bail!("{failed} of {} containers not put in place", containers.len());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_containers_are_named_by_hash_and_stage() {
        assert_eq!(named(Path::new(r"x\0123456789abcdef.pixel.cdxil")), Some(("0123456789abcdef", "pixel")));
        assert_eq!(named(Path::new("0123456789abcdef.pixel.dxil")), None);
        assert_eq!(named(Path::new("0123456789abcdef.hull.cdxil")), None);
    }
}

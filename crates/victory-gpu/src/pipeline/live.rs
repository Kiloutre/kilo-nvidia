//! Shaders put in place of the run's own translations while the title runs, to see a change
//! of the translator, or of one shader, in the scene on screen without a restart.
//!
//! `VICTORY_SHADER_OVERRIDE=<folder>`: the live thread (`crate::live`) looks at the folder
//! every 100 ms. A file there named after a shader as the logs name it, its 16-digit hash and
//! its stage, replaces that shader's translation in every host pipeline that uses it, from
//! the next draw on; a file taken out gives the run's own translation back:
//!
//! - `<hash>.<stage>.host`: a whole translation, as `victory live-shader` writes it from the
//!   container (`VICTORY_SHADER_SAVE` saves them as `<hash>.<stage>.cdxil`) with the
//!   translator of the build it is run from. Its bindings may differ from the run's own.
//! - `<hash>.<stage>.dxil`: the DXIL alone (hand-edited, or from another compiler); the
//!   bindings stay those of the run's own translation, so it must declare the same ones.
//!
//! `<stage>` is `vertex`, `pixel`, `mesh` or `compute`. The pipelines are made again on the
//! live thread; the draws use the old ones until the new one is there. Pipelines made with
//! the sample-mask twin of a pixel shader (`-mask`) keep theirs. The replaced host pipelines
//! are never freed (lists recorded with them may still be on the GPU): a few each change.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, Weak};

use super::Shader;
use super::host::HostPipeline;
use super::make::Pending;
use victory_shader::emit::HostShader;

const STAGES: [&str; 4] = ["vertex", "pixel", "mesh", "compute"];

/// What a file puts in place of a shader's translation.
enum Put {
    Whole(HostShader),
    Dxil(Vec<u8>),
}

/// The overrides in force, by (hash, stage).
static PUT: Mutex<Option<HashMap<(String, &'static str), Active>>> = Mutex::new(None);

struct Active {
    digest: blake3::Hash,
    whole: bool,
    retry: bool,
    put: Arc<Put>,
}

/// Resolve both sibling formats together. A rename or removal notification
/// can arrive after the other file has already been installed.
fn payload(dir: &Path, hash: &str, stage: &str) -> std::io::Result<Option<(bool, Vec<u8>)>> {
    for (extension, whole) in [("host", true), ("dxil", false)] {
        match std::fs::read(dir.join(format!("{hash}.{stage}.{extension}"))) {
            Ok(bytes) => return Ok(Some((whole, bytes))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(None)
}

/// The host pipelines draws have asked for since overrides began.
static KNOWN: Mutex<Vec<Weak<Pending>>> = Mutex::new(Vec::new());

/// Pipelines met after an override for one of their shaders came: made on the live thread.
static LATE: Mutex<Vec<Weak<Pending>>> = Mutex::new(Vec::new());

/// Whether a shader override folder was given.
fn active() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_OVERRIDE").is_some_and(|v| !v.is_empty()))
}

/// Whether some override is in force (cheap: read at each draw's pipeline).
static ANY: AtomicBool = AtomicBool::new(false);

/// The hash and stage a file name gives, and whether it is a whole translation.
fn named(name: &str) -> Option<(String, &'static str, bool)> {
    let (rest, whole) = if let Some(r) = name.strip_suffix(".host") {
        (r, true)
    } else {
        (name.strip_suffix(".dxil")?, false)
    };
    let (hash, stage) = rest.split_once('.')?;
    let stage = STAGES.iter().find(|&&s| s == stage)?;
    (hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit())).then(|| (hash.to_ascii_lowercase(), *stage, whole))
}

/// Whether `name` is the name of an override file.
pub(crate) fn is_override(name: &str) -> bool {
    named(name).is_some()
}

/// The host pipeline to use instead of `p`'s own, if one was made from overrides. Notes `p`
/// on its first call, so that later overrides reach it.
pub(crate) fn replaced(p: &Arc<Pending>) -> Option<&'static HostPipeline> {
    if !active() {
        return None;
    }
    if !p.known_live.load(Relaxed) && !p.known_live.swap(true, Relaxed) {
        KNOWN.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(p));
        if ANY.load(Relaxed) && touched(p) {
            LATE.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(p));
        }
    }
    let ptr = p.replaced.load(Acquire);
    // SAFETY: set only from `Box::leak`, never freed.
    (!ptr.is_null()).then(|| unsafe { &*ptr })
}

/// Whether an override in force is for one of `p`'s shaders.
fn touched(p: &Pending) -> bool {
    let put = PUT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(put) = put.as_ref() else { return false };
    p.shaders().iter().any(|s| put.contains_key(&(s.hash.clone(), s.stage)))
}

/// The live thread saw file `name` in `dir` come or change (`there`), or go.
pub(crate) fn changed(dir: &Path, name: &str, _there: bool) {
    let Some((hash, stage, _)) = named(name) else { return };
    let bytes = match payload(dir, &hash, stage) {
        Ok(bytes) => bytes,
        Err(e) => {
            tracing::warn!(file = name, error = %e, "live: cannot read override");
            return;
        }
    };
    let key = (hash.clone(), stage);
    let version = bytes.as_ref().map(|(whole, data)| (*whole, blake3::hash(data)));
    if let Some((whole, digest)) = version {
        let all = PUT.lock().unwrap_or_else(|e| e.into_inner());
        if all.as_ref().and_then(|all| all.get(&key)).is_some_and(|p| {
            !p.retry && p.whole == whole && p.digest == digest
        }) {
            return;
        }
    }
    let active = match bytes.zip(version) {
        Some(((whole, data), (_, digest))) => {
            let put = if whole {
                let Some(host) = crate::shader_cache::decode_live(&data) else {
                    tracing::warn!(file = name, "live: invalid translation; keeping the active override");
                    return;
                };
                Put::Whole(host)
            } else {
                Put::Dxil(data)
            };
            Some(Active { digest, whole, retry: false, put: Arc::new(put) })
        }
        None => None,
    };
    {
        let mut all = PUT.lock().unwrap_or_else(|e| e.into_inner());
        let all = all.get_or_insert_with(HashMap::new);
        if let Some(active) = active {
            all.insert(key.clone(), active);
        } else {
            all.remove(&key);
        }
        ANY.store(!all.is_empty(), Relaxed);
    }
    let pendings: Vec<Arc<Pending>> = {
        let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
        known.retain(|w| w.strong_count() > 0);
        known.iter().filter_map(Weak::upgrade).collect()
    };
    let mut made = 0;
    let mut failed = 0;
    for p in pendings.iter().filter(|p| p.shaders().iter().any(|s| s.hash == hash && s.stage == stage)) {
        match remake(p) {
            Ok(()) => made += 1,
            Err(e) => {
                failed += 1;
                if failed == 1 {
                    tracing::warn!(shader = %hash, stage, error = %e, "live: a pipeline with this override was not made; it keeps the one it had");
                }
            }
        }
    }
    if failed != 0 {
        let mut all = PUT.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(active) = all.as_mut().and_then(|all| all.get_mut(&key)) {
            active.retry = true;
        }
    }
    let what = match version {
        Some((true, _)) => "translation put in place",
        Some((false, _)) => "DXIL put in place",
        None => "own translation back",
    };
    tracing::info!(
        shader = %hash,
        stage,
        payload_blake3 = ?version.map(|(_, digest)| digest.to_hex().to_string()),
        pipelines = made,
        failed,
        "live: {what} (pipelines not drawn with yet take it when first drawn)"
    );
}

/// Pipelines met after their override came: made now. Called by the live thread.
pub(crate) fn make_late() {
    let late: Vec<_> = std::mem::take(&mut *LATE.lock().unwrap_or_else(|e| e.into_inner()));
    for p in late.iter().filter_map(Weak::upgrade) {
        if let Err(e) = remake(&p) {
            let mut all = PUT.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(all) = all.as_mut() {
                for shader in p.shaders() {
                    if let Some(active) = all.get_mut(&(shader.hash.clone(), shader.stage)) {
                        active.retry = true;
                    }
                }
            }
            tracing::warn!(shaders = ?p.shaders(), error = %e, "live: a pipeline met after its override was not made");
        }
    }
}

/// Makes `p` again from its shaders with the overrides in force (or puts its own back when
/// none is for it).
fn remake(p: &Pending) -> Result<(), String> {
    // Take only the matching payload handles. Pipeline compilation runs outside
    // the lock and never copies unrelated shader bytes.
    let overrides: Vec<_> = {
        let all = PUT.lock().unwrap_or_else(|e| e.into_inner());
        p.shaders().iter().map(|s| {
            all.as_ref()?.get(&(s.hash.clone(), s.stage)).map(|active| Arc::clone(&active.put))
        }).collect()
    };
    let mut any = false;
    let mut shaders: Vec<Arc<Shader>> = Vec::with_capacity(p.shaders().len());
    for (s, replacement) in p.shaders().iter().zip(overrides) {
        let host = match replacement.as_deref() {
            None => {
                shaders.push(s.clone());
                continue;
            }
            Some(Put::Whole(host)) => host.clone(),
            Some(Put::Dxil(dxil)) => {
                let own = s.translated().ok_or("the run's own translation failed, and DXIL alone has no bindings")?;
                HostShader { dxil: dxil.clone(), ..own.host.clone() }
            }
        };
        any = true;
        shaders.push(s.with_translation(host)?);
    }
    if !any {
        p.replaced.store(std::ptr::null_mut(), Relaxed);
        return Ok(());
    }
    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| HostPipeline::new(&shaders, p.graphics.as_deref())))
        .map_err(|_| "making it panicked".to_owned())?
        .ok_or("the host refused it (the log says why)")?;
    p.replaced.store(Box::leak(Box::new(made)), Release);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn override_siblings_restore_the_surviving_payload_before_stock() {
        let dir = tempfile::tempdir().unwrap();
        let hash = "0123456789abcdef";
        let dxil = dir.path().join(format!("{hash}.pixel.dxil"));
        let host = dir.path().join(format!("{hash}.pixel.host"));
        let selected = || payload(dir.path(), hash, "pixel").unwrap();
        assert_eq!(selected(), None);
        std::fs::write(&dxil, [1]).unwrap();
        assert_eq!(selected(), Some((false, vec![1])));
        std::fs::write(&host, [2]).unwrap();
        assert_eq!(selected(), Some((true, vec![2])));
        std::fs::remove_file(host).unwrap();
        assert_eq!(selected(), Some((false, vec![1])));
        std::fs::remove_file(dxil).unwrap();
        assert_eq!(selected(), None);
    }

    #[test]
    fn unchanged_payload_reuses_the_active_translation_and_removal_restores_stock() {
        let dir = tempfile::tempdir().unwrap();
        let name = "fedcba9876543210.pixel.dxil";
        let key = ("fedcba9876543210".to_owned(), "pixel");
        let current = || {
            PUT.lock().unwrap().as_ref()?.get(&key).map(|p| Arc::clone(&p.put))
        };
        std::fs::write(dir.path().join(name), [3, 5]).unwrap();
        changed(dir.path(), name, true);
        let before = current().unwrap();
        changed(dir.path(), name, true);
        assert!(Arc::ptr_eq(&before, &current().unwrap()));
        std::fs::write(dir.path().join(name), [7, 11]).unwrap();
        changed(dir.path(), name, true);
        assert!(!Arc::ptr_eq(&before, &current().unwrap()));
        std::fs::remove_file(dir.path().join(name)).unwrap();
        changed(dir.path(), name, false);
        assert!(current().is_none());
    }

    #[test]
    fn override_files_are_named_by_hash_and_stage() {
        assert_eq!(named("0123456789abcdef.pixel.dxil"), Some(("0123456789abcdef".into(), "pixel", false)));
        assert_eq!(named("0123456789ABCDEF.compute.host"), Some(("0123456789abcdef".into(), "compute", true)));
        assert_eq!(named("0123456789abcdef.pixel.cdxil"), None);
        assert_eq!(named("0123456789abcde.pixel.dxil"), None);
        assert_eq!(named("0123456789abcdef.hull.dxil"), None);
        assert_eq!(named("0123456789abcdef-mask.pixel.dxil"), None);
    }
}

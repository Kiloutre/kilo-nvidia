//! Host presentation size, independent of the title's render resolution
//! (`VICTORY_MENU_DISPLAY_SIZE`, the F1 menu's DISPLAY SIZE: unset, the
//! title's own size as before). The compositor draws the presented plane
//! (and the interface over it) into a swap chain of the height picked; the
//! title's render targets keep their size, so the scene costs what it did.
//! Frame-generation swap chains retain the title's output size: their
//! motion, HUD and generated-frame resources must agree on that extent.

pub(crate) const VARIABLE: &str = "VICTORY_MENU_DISPLAY_SIZE";

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

static AVAILABLE: AtomicBool = AtomicBool::new(false);
static FAILED_HEIGHT: AtomicU32 = AtomicU32::new(0);
static NATIVE_ONCE: AtomicBool = AtomicBool::new(false);

/// Whether a change shows at once: a present has found a plane a shader can
/// read and no frame generation holds the swap chain's size.
pub(crate) fn available() -> bool {
    AVAILABLE.load(Relaxed) && !crate::streamline::presentation_size_fixed()
}

/// The menu sets the variable at once (`Menu::apply_live`).
fn choice() -> String {
    std::env::var(VARIABLE).unwrap_or_default()
}

/// Do not retry the same failed compositor at every present. A different
/// selection can try again; the native image remains available meanwhile.
pub(crate) fn failed() {
    FAILED_HEIGHT.store(choice().parse().unwrap_or(0), Relaxed);
}

/// The next present keeps the title's size (its fallback while the
/// compositor is not there yet), and the one after tries again.
pub(crate) fn native_once() {
    NATIVE_ONCE.store(true, Relaxed);
}

pub(crate) fn failed_selection() -> bool {
    let height = choice().parse::<u32>().unwrap_or(0);
    height != 0 && FAILED_HEIGHT.load(Relaxed) == height
}

pub(crate) fn current(native: (u32, u32), sampleable: bool, framegen_ready: bool) -> (u32, u32) {
    let choice = choice();
    let height = choice.parse::<u32>().unwrap_or(0);
    let failed = height != 0 && FAILED_HEIGHT.load(Relaxed) == height;
    if !failed {
        FAILED_HEIGHT.store(0, Relaxed);
    }
    AVAILABLE.store(sampleable && !framegen_ready && native.0 != 0 && native.1 != 0, Relaxed);
    if NATIVE_ONCE.swap(false, Relaxed) || failed {
        return native;
    }
    select(&choice, native, sampleable, framegen_ready)
}

fn select(choice: &str, native: (u32, u32), sampleable: bool, framegen_ready: bool) -> (u32, u32) {
    if !sampleable || framegen_ready || native.0 == 0 || native.1 == 0 {
        return native;
    }
    let height: u32 = match choice {
        "720" => 720,
        "1080" => 1080,
        "1440" => 1440,
        "2160" => 2160,
        _ => return native,
    };
    // Keep the presented plane's proportions, including non-16:9 images.
    let width = (u64::from(native.0) * u64::from(height) + u64::from(native.1) / 2) / u64::from(native.1);
    if width == 0 || width > 16_384 {
        return native;
    }
    (width as u32, height)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presentation_size_preserves_aspect_and_native_choice() {
        assert_eq!(select("1080", (2560, 1440), true, false), (1920, 1080));
        assert_eq!(select("2160", (2560, 1440), true, false), (3840, 2160));
        assert_eq!(select("720", (1600, 1200), true, false), (960, 720));
        assert_eq!(select("", (1280, 720), true, false), (1280, 720));
        assert_eq!(select("native", (1280, 720), true, false), (1280, 720));
        assert_eq!(select("bad", (1280, 720), true, false), (1280, 720));
    }

    #[test]
    fn incompatible_presentations_keep_their_extent() {
        for (native, sampleable, framegen) in [
            ((2560, 1440), false, false),
            ((2560, 1440), true, true),
            ((0, 1440), true, false),
            ((2560, 0), true, false),
            ((u32::MAX, 1), true, false),
        ] {
            assert_eq!(select("2160", native, sampleable, framegen), native);
        }
    }
}

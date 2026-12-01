//! Settings that can change after Streamline and its device have initialized.
//!
//! Read one preset for the complete dispatch: optimal-size queries, options and
//! telemetry must describe the same network even if the menu changes meanwhile.
//! Streamline accepts network changes through `slDLSSSetOptions`; its resources
//! remain owned by the plugin, including resources referenced by earlier lists.
//! https://github.com/NVIDIA-RTX/Streamline/blob/main/docs/ProgrammingGuideDLSS.md

use super::plan;

/// Whether this run initialized DLSS and can change its options. Loading a
/// missing plugin or changing the device's feature set still needs a restart.
pub fn available() -> bool {
    super::PLAN.get().is_some_and(|p| p.dlss)
        && super::DLSS_READY.load(std::sync::atomic::Ordering::Acquire)
        && !super::DLSS_GIVEN_UP.load(std::sync::atomic::Ordering::Relaxed)
}

/// The model the F1 menu last picked (it sets the variable at once), or the
/// one the run started with. A cleared variable selects the default network.
pub(super) fn preset(startup: u32) -> u32 {
    if !available() {
        return startup;
    }
    match std::env::var("VICTORY_DLSS_PRESET") {
        Ok(value) => selected_preset(startup, Some(&value)),
        Err(std::env::VarError::NotPresent) => selected_preset(startup, None),
        Err(_) => startup,
    }
}

fn selected_preset(startup: u32, value: Option<&str>) -> u32 {
    value.map_or(0, |name| plan::preset(name).unwrap_or(startup))
}

/// Kept under the same mutex as Streamline calls. A network change invalidates
/// optimal-size answers and temporal history even if the image sizes match.
#[derive(Default)]
pub(super) struct State {
    preset: Option<u32>,
}

impl State {
    pub(super) const fn new() -> Self {
        Self { preset: None }
    }

    pub(super) fn update(&mut self, preset: u32) -> bool {
        let changed = self.preset != Some(preset);
        self.preset = Some(preset);
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn network_changes_reset_history_including_returning_to_default() {
        let mut state = State::default();
        assert!(state.update(11));
        assert!(!state.update(11));
        assert!(state.update(13));
        assert!(state.update(0));
        assert!(!state.update(0));
    }

    #[test]
    fn cleared_preset_selects_default_and_invalid_value_preserves_startup() {
        assert_eq!(selected_preset(11, None), 0);
        assert_eq!(selected_preset(11, Some("")), 0);
        assert_eq!(selected_preset(11, Some("default")), 0);
        assert_eq!(selected_preset(11, Some("m")), 13);
        assert_eq!(selected_preset(11, Some("auto")), plan::AUTO);
        assert_eq!(selected_preset(11, Some("invalid")), 11);
    }
}

//! The steps of a tilt series' processing, each with a stable machine id
//! (`id`, used in JSON and for matching) and an English display label
//! (`label`, what progress lines say). Progress lines look like
//! `Step 3/8 · Choosing patch layout 2/5`: the label may be followed by
//! counters or details, so a label is matched by its beginning (`id_of`).
//! The window maps the ids to its own (Chinese) names where it shows them.

pub const ALIGN: &str = "Tilt alignment";
pub const CTF: &str = "CTF fit";
pub const PREVIEW: &str = "Alignment preview";
pub const TILES: &str = "Choosing patch layout";
pub const VIEWS: &str = "Choosing views to leave out";
pub const LEVEL: &str = "Estimating thickness and tilt";
pub const RECONSTRUCT: &str = "Reconstruction";
pub const N2N: &str = "Noise2Noise training";
pub const DENOISE: &str = "Denoising";
pub const DECONV: &str = "Deconvolution";
pub const WEDGE: &str = "Missing wedge";
pub const MEMBRANES: &str = "Membrane segmentation";
pub const EXPORT: &str = "RELION 5 export";

/// (id, label) of every step.
pub const STEPS: [(&str, &str); 13] = [
    ("align", ALIGN),
    ("ctf", CTF),
    ("preview", PREVIEW),
    ("tiles", TILES),
    ("views", VIEWS),
    ("level", LEVEL),
    ("reconstruct", RECONSTRUCT),
    ("n2n", N2N),
    ("denoise", DENOISE),
    ("deconv", DECONV),
    ("wedge", WEDGE),
    ("membranes", MEMBRANES),
    ("export", EXPORT),
];

/// The id of the step whose label `text` begins with.
pub fn id_of(text: &str) -> Option<&'static str> {
    STEPS.iter().find(|(_, l)| text.starts_with(l)).map(|(i, _)| *i)
}

/// The k of "Step k/N" at the start of a progress line, and the rest after " · ".
pub fn parse(stage: &str) -> Option<(usize, &str)> {
    let rest = stage.strip_prefix("Step ")?;
    let (k, tail) = rest.split_once('/')?;
    let k: usize = k.trim().parse().ok()?;
    let label = tail.split_once(" · ").map_or("", |(_, l)| l);
    Some((k, label))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_unique_and_found_from_labels() {
        let mut ids: Vec<_> = STEPS.iter().map(|s| s.0).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), STEPS.len());
        assert_eq!(id_of("Choosing patch layout 2/5"), Some("tiles"));
        assert_eq!(id_of("Reconstruction (even half): aligned stack"), Some("reconstruct"));
        assert_eq!(id_of("something else"), None);
    }

    #[test]
    fn progress_lines_are_parsed() {
        assert_eq!(parse("Step 3/8 · Choosing patch layout"), Some((3, "Choosing patch layout")));
        assert_eq!(parse("Step 12/20"), Some((12, "")));
        assert_eq!(parse("finding particles"), None);
    }
}

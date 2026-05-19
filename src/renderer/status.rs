#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderStatus {
    Drawn,
    NeedsReconfigure,
    OutOfMemory,
    Skipped,
}

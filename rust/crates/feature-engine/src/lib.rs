pub mod audit;
pub mod db;
pub mod features;
pub mod snapshot;

pub use audit::{audit_gate2, Gate2Report};
pub use features::{
    compute_feature_set_v1, FeatureComputationOutput, FeatureInputs, FEATURE_SET_VERSION,
    TARGET_HORIZON_SESSIONS, WARMUP_SESSIONS,
};
pub use snapshot::{
    default_snapshot_path, export_parquet_snapshot, SnapshotExportReport,
};

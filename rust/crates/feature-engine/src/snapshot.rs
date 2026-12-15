use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::{
    ArrayRef, BooleanArray, Float64Array, Int16Array, Int32Array, RecordBatch, StringArray,
    TimestampMicrosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use chrono::{DateTime, Utc};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use serde::{Deserialize, Serialize};
use shared_types::{EngineeredFeatureRow, QuantError, Result};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotExportReport {
    pub path: String,
    pub feature_set_version: String,
    pub rows_exported: usize,
    pub rows_with_targets: usize,
    pub tail_rows_null_targets: usize,
    pub first_timestamp: String,
    pub last_timestamp: String,
}

/// Builds the canonical snapshot filename:
/// `<base_dir>/features_<version>_<YYYY-MM>.parquet`
pub fn default_snapshot_path(
    base_dir: &Path,
    feature_set_version: &str,
    last_timestamp: DateTime<Utc>,
) -> PathBuf {
    let ym = last_timestamp.format("%Y-%m");
    base_dir.join(format!("features_{feature_set_version}_{ym}.parquet"))
}

fn build_schema() -> Arc<Schema> {
    let tz: Option<Arc<str>> = Some(Arc::from("UTC"));
    let fields = vec![
        Field::new(
            "timestamp",
            DataType::Timestamp(TimeUnit::Microsecond, tz),
            false,
        ),
        Field::new("feature_set_version", DataType::Utf8, false),
        // A. Market & Technical NVDA (14)
        Field::new("nvda_log_ret_1d", DataType::Float64, false),
        Field::new("nvda_log_ret_5d", DataType::Float64, false),
        Field::new("nvda_log_ret_20d", DataType::Float64, false),
        Field::new("nvda_dist_sma20", DataType::Float64, false),
        Field::new("nvda_dist_sma50", DataType::Float64, false),
        Field::new("nvda_realized_vol_5d", DataType::Float64, false),
        Field::new("nvda_realized_vol_20d", DataType::Float64, false),
        Field::new("nvda_atr_norm_14d", DataType::Float64, false),
        Field::new("nvda_garman_klass_vol", DataType::Float64, false),
        Field::new("nvda_rsi_14", DataType::Float64, false),
        Field::new("nvda_macd_line", DataType::Float64, false),
        Field::new("nvda_macd_hist", DataType::Float64, false),
        Field::new("nvda_bb_pos_20", DataType::Float64, false),
        Field::new("nvda_rel_vol_20d", DataType::Float64, false),
        // B. Ecosystem & Indices (10)
        Field::new("tsm_ret_5d", DataType::Float64, false),
        Field::new("asml_ret_5d", DataType::Float64, false),
        Field::new("amd_ret_5d", DataType::Float64, false),
        Field::new("intc_ret_5d", DataType::Float64, false),
        Field::new("msft_ret_5d", DataType::Float64, false),
        Field::new("meta_ret_5d", DataType::Float64, false),
        Field::new("soxx_ret_5d", DataType::Float64, false),
        Field::new("qqq_ret_5d", DataType::Float64, false),
        Field::new("corr_nvda_soxx_20d", DataType::Float64, false),
        Field::new("corr_nvda_qqq_20d", DataType::Float64, false),
        // C. Macroeconomics (6)
        Field::new("vix_level", DataType::Float64, false),
        Field::new("vix_chg_5d", DataType::Float64, false),
        Field::new("us10y_level", DataType::Float64, false),
        Field::new("us10y_chg_5d", DataType::Float64, false),
        Field::new("fed_funds_rate", DataType::Float64, false),
        Field::new("cpi_yoy", DataType::Float64, false),
        // D. Fundamentals & Calendar (8)
        Field::new("days_to_next_earnings", DataType::Int32, false),
        Field::new("days_since_last_earnings", DataType::Int32, false),
        Field::new("last_eps_surprise_pct", DataType::Float64, false),
        Field::new("last_yoy_rev_growth", DataType::Float64, false),
        Field::new("dow_sin", DataType::Float64, false),
        Field::new("dow_cos", DataType::Float64, false),
        Field::new("month_sin", DataType::Float64, false),
        Field::new("month_cos", DataType::Float64, false),
        // Targets t+5 (nullable for tail rows)
        Field::new("target_dir_5d", DataType::Int16, true),
        Field::new("target_ret_5d", DataType::Float64, true),
        Field::new("target_vol_5d", DataType::Float64, true),
        // Quality flag
        Field::new("is_valid_row", DataType::Boolean, false),
    ];
    Arc::new(Schema::new(fields))
}

fn extract_required_f64(
    rows: &[&EngineeredFeatureRow],
    name: &str,
    getter: impl Fn(&EngineeredFeatureRow) -> Option<f64>,
) -> Result<ArrayRef> {
    let mut vals = Vec::with_capacity(rows.len());
    for row in rows {
        match getter(row) {
            Some(v) if v.is_finite() => vals.push(v),
            Some(v) => {
                return Err(QuantError::Validation(format!(
                    "non-finite value {v} in feature '{name}' at {}",
                    row.timestamp
                )));
            }
            None => {
                return Err(QuantError::Validation(format!(
                    "unexpected NULL in valid row for feature '{name}' at {}",
                    row.timestamp
                )));
            }
        }
    }
    Ok(Arc::new(Float64Array::from(vals)))
}

fn extract_required_i32(
    rows: &[&EngineeredFeatureRow],
    name: &str,
    getter: impl Fn(&EngineeredFeatureRow) -> Option<i32>,
) -> Result<ArrayRef> {
    let mut vals = Vec::with_capacity(rows.len());
    for row in rows {
        match getter(row) {
            Some(v) => vals.push(v),
            None => {
                return Err(QuantError::Validation(format!(
                    "unexpected NULL in valid row for feature '{name}' at {}",
                    row.timestamp
                )));
            }
        }
    }
    Ok(Arc::new(Int32Array::from(vals)))
}

/// Exports all rows with `is_valid_row == true` into an immutable Parquet snapshot.
/// Tail rows with NULL targets (`t+5`) are preserved so inference/audit has full history;
/// Python's `data_loader` filters NULL targets only when building Walk-Forward folds.
pub fn export_parquet_snapshot(
    rows: &[EngineeredFeatureRow],
    output_path: &Path,
    overwrite: bool,
) -> Result<SnapshotExportReport> {
    if output_path.exists() && !overwrite {
        return Err(QuantError::Validation(format!(
            "snapshot already exists and is immutable: {} (pass --overwrite-snapshot to replace)",
            output_path.display()
        )));
    }

    let valid_rows: Vec<&EngineeredFeatureRow> = rows.iter().filter(|r| r.is_valid_row).collect();
    if valid_rows.is_empty() {
        return Err(QuantError::Validation(
            "cannot export Parquet snapshot: zero rows with is_valid_row = true".to_string(),
        ));
    }

    // Verify strictly ascending timestamp order and single feature_set_version
    let version = valid_rows[0].feature_set_version.clone();
    for pair in valid_rows.windows(2) {
        if pair[1].timestamp <= pair[0].timestamp {
            return Err(QuantError::Validation(format!(
                "rows must be strictly sorted by timestamp ascending ({} >= {})",
                pair[0].timestamp, pair[1].timestamp
            )));
        }
        if pair[1].feature_set_version != version {
            return Err(QuantError::Validation(format!(
                "mixed feature_set_version in snapshot: '{}' vs '{}'",
                version, pair[1].feature_set_version
            )));
        }
    }

    let schema = build_schema();

    let timestamps: ArrayRef = Arc::new(
        TimestampMicrosecondArray::from(
            valid_rows
                .iter()
                .map(|r| r.timestamp.timestamp_micros())
                .collect::<Vec<_>>(),
        )
        .with_timezone("UTC"),
    );
    let versions: ArrayRef = Arc::new(StringArray::from(
        valid_rows
            .iter()
            .map(|r| r.feature_set_version.as_str())
            .collect::<Vec<_>>(),
    ));

    let columns: Vec<ArrayRef> = vec![
        timestamps,
        versions,
        extract_required_f64(&valid_rows, "nvda_log_ret_1d", |r| r.nvda_log_ret_1d)?,
        extract_required_f64(&valid_rows, "nvda_log_ret_5d", |r| r.nvda_log_ret_5d)?,
        extract_required_f64(&valid_rows, "nvda_log_ret_20d", |r| r.nvda_log_ret_20d)?,
        extract_required_f64(&valid_rows, "nvda_dist_sma20", |r| r.nvda_dist_sma20)?,
        extract_required_f64(&valid_rows, "nvda_dist_sma50", |r| r.nvda_dist_sma50)?,
        extract_required_f64(&valid_rows, "nvda_realized_vol_5d", |r| {
            r.nvda_realized_vol_5d
        })?,
        extract_required_f64(&valid_rows, "nvda_realized_vol_20d", |r| {
            r.nvda_realized_vol_20d
        })?,
        extract_required_f64(&valid_rows, "nvda_atr_norm_14d", |r| r.nvda_atr_norm_14d)?,
        extract_required_f64(&valid_rows, "nvda_garman_klass_vol", |r| {
            r.nvda_garman_klass_vol
        })?,
        extract_required_f64(&valid_rows, "nvda_rsi_14", |r| r.nvda_rsi_14)?,
        extract_required_f64(&valid_rows, "nvda_macd_line", |r| r.nvda_macd_line)?,
        extract_required_f64(&valid_rows, "nvda_macd_hist", |r| r.nvda_macd_hist)?,
        extract_required_f64(&valid_rows, "nvda_bb_pos_20", |r| r.nvda_bb_pos_20)?,
        extract_required_f64(&valid_rows, "nvda_rel_vol_20d", |r| r.nvda_rel_vol_20d)?,
        extract_required_f64(&valid_rows, "tsm_ret_5d", |r| r.tsm_ret_5d)?,
        extract_required_f64(&valid_rows, "asml_ret_5d", |r| r.asml_ret_5d)?,
        extract_required_f64(&valid_rows, "amd_ret_5d", |r| r.amd_ret_5d)?,
        extract_required_f64(&valid_rows, "intc_ret_5d", |r| r.intc_ret_5d)?,
        extract_required_f64(&valid_rows, "msft_ret_5d", |r| r.msft_ret_5d)?,
        extract_required_f64(&valid_rows, "meta_ret_5d", |r| r.meta_ret_5d)?,
        extract_required_f64(&valid_rows, "soxx_ret_5d", |r| r.soxx_ret_5d)?,
        extract_required_f64(&valid_rows, "qqq_ret_5d", |r| r.qqq_ret_5d)?,
        extract_required_f64(&valid_rows, "corr_nvda_soxx_20d", |r| {
            r.corr_nvda_soxx_20d
        })?,
        extract_required_f64(&valid_rows, "corr_nvda_qqq_20d", |r| r.corr_nvda_qqq_20d)?,
        extract_required_f64(&valid_rows, "vix_level", |r| r.vix_level)?,
        extract_required_f64(&valid_rows, "vix_chg_5d", |r| r.vix_chg_5d)?,
        extract_required_f64(&valid_rows, "us10y_level", |r| r.us10y_level)?,
        extract_required_f64(&valid_rows, "us10y_chg_5d", |r| r.us10y_chg_5d)?,
        extract_required_f64(&valid_rows, "fed_funds_rate", |r| r.fed_funds_rate)?,
        extract_required_f64(&valid_rows, "cpi_yoy", |r| r.cpi_yoy)?,
        extract_required_i32(&valid_rows, "days_to_next_earnings", |r| {
            r.days_to_next_earnings
        })?,
        extract_required_i32(&valid_rows, "days_since_last_earnings", |r| {
            r.days_since_last_earnings
        })?,
        extract_required_f64(&valid_rows, "last_eps_surprise_pct", |r| {
            r.last_eps_surprise_pct
        })?,
        extract_required_f64(&valid_rows, "last_yoy_rev_growth", |r| {
            r.last_yoy_rev_growth
        })?,
        extract_required_f64(&valid_rows, "dow_sin", |r| r.dow_sin)?,
        extract_required_f64(&valid_rows, "dow_cos", |r| r.dow_cos)?,
        extract_required_f64(&valid_rows, "month_sin", |r| r.month_sin)?,
        extract_required_f64(&valid_rows, "month_cos", |r| r.month_cos)?,
        Arc::new(Int16Array::from(
            valid_rows
                .iter()
                .map(|r| r.target_dir_5d)
                .collect::<Vec<_>>(),
        )),
        Arc::new(Float64Array::from(
            valid_rows
                .iter()
                .map(|r| r.target_ret_5d)
                .collect::<Vec<_>>(),
        )),
        Arc::new(Float64Array::from(
            valid_rows
                .iter()
                .map(|r| r.target_vol_5d)
                .collect::<Vec<_>>(),
        )),
        Arc::new(BooleanArray::from(
            valid_rows.iter().map(|r| r.is_valid_row).collect::<Vec<_>>(),
        )),
    ];

    let batch = RecordBatch::try_new(schema.clone(), columns)
        .map_err(|e| QuantError::Validation(format!("failed building Arrow RecordBatch: {e}")))?;

    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            QuantError::Config(format!(
                "failed creating snapshot directory '{}': {e}",
                parent.display()
            ))
        })?;
    }

    let tmp_path = output_path.with_extension("parquet.tmp");
    let file = File::create(&tmp_path).map_err(|e| {
        QuantError::Config(format!(
            "failed creating temp snapshot '{}': {e}",
            tmp_path.display()
        ))
    })?;

    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .build();

    let mut writer = ArrowWriter::try_new(file, schema, Some(props))
        .map_err(|e| QuantError::Validation(format!("failed initializing Parquet writer: {e}")))?;
    writer
        .write(&batch)
        .map_err(|e| QuantError::Validation(format!("failed writing Parquet batch: {e}")))?;
    writer
        .close()
        .map_err(|e| QuantError::Validation(format!("failed closing Parquet writer: {e}")))?;

    fs::rename(&tmp_path, output_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        QuantError::Config(format!(
            "failed finalizing snapshot '{}': {e}",
            output_path.display()
        ))
    })?;

    let rows_with_targets = valid_rows
        .iter()
        .filter(|r| {
            r.target_dir_5d.is_some() && r.target_ret_5d.is_some() && r.target_vol_5d.is_some()
        })
        .count();
    let tail_rows_null_targets = valid_rows.len() - rows_with_targets;

    Ok(SnapshotExportReport {
        path: output_path.display().to_string(),
        feature_set_version: version,
        rows_exported: valid_rows.len(),
        rows_with_targets,
        tail_rows_null_targets,
        first_timestamp: valid_rows.first().unwrap().timestamp.to_rfc3339(),
        last_timestamp: valid_rows.last().unwrap().timestamp.to_rfc3339(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Array;
    use chrono::TimeZone;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    fn sample_row(day: u32, is_valid_row: bool, with_targets: bool) -> EngineeredFeatureRow {
        EngineeredFeatureRow {
            timestamp: Utc.with_ymd_and_hms(2026, 12, day, 21, 0, 0).unwrap(),
            feature_set_version: "v1.0".to_string(),
            nvda_log_ret_1d: Some(0.01),
            nvda_log_ret_5d: Some(0.03),
            nvda_log_ret_20d: Some(0.08),
            nvda_dist_sma20: Some(0.02),
            nvda_dist_sma50: Some(0.05),
            nvda_realized_vol_5d: Some(0.025),
            nvda_realized_vol_20d: Some(0.028),
            nvda_atr_norm_14d: Some(0.03),
            nvda_garman_klass_vol: Some(0.022),
            nvda_rsi_14: Some(60.0),
            nvda_macd_line: Some(1.2),
            nvda_macd_hist: Some(0.3),
            nvda_bb_pos_20: Some(0.7),
            nvda_rel_vol_20d: Some(1.1),
            tsm_ret_5d: Some(0.02),
            asml_ret_5d: Some(0.01),
            amd_ret_5d: Some(-0.01),
            intc_ret_5d: Some(0.005),
            msft_ret_5d: Some(0.015),
            meta_ret_5d: Some(0.02),
            soxx_ret_5d: Some(0.018),
            qqq_ret_5d: Some(0.012),
            corr_nvda_soxx_20d: Some(0.85),
            corr_nvda_qqq_20d: Some(0.75),
            vix_level: Some(15.5),
            vix_chg_5d: Some(-0.05),
            us10y_level: Some(4.2),
            us10y_chg_5d: Some(0.03),
            fed_funds_rate: Some(4.5),
            cpi_yoy: Some(0.026),
            days_to_next_earnings: Some(30),
            days_since_last_earnings: Some(15),
            last_eps_surprise_pct: Some(0.12),
            last_yoy_rev_growth: Some(0.94),
            dow_sin: Some(0.0),
            dow_cos: Some(1.0),
            month_sin: Some(-0.5),
            month_cos: Some(0.866),
            target_dir_5d: with_targets.then_some(1),
            target_ret_5d: with_targets.then_some(0.04),
            target_vol_5d: with_targets.then_some(0.021),
            is_valid_row,
        }
    }

    #[test]
    fn exports_valid_rows_preserves_tail_nulls_and_enforces_immutability() {
        let dir = std::env::temp_dir().join(format!(
            "nvda_snapshot_test_{}",
            uuid::Uuid::new_v4()
        ));
        let path = default_snapshot_path(
            &dir,
            "v1.0",
            Utc.with_ymd_and_hms(2026, 12, 11, 21, 0, 0).unwrap(),
        );
        assert!(path.ends_with("features_v1.0_2026-12.parquet"));

        let rows = vec![
            sample_row(1, false, true), // warm-up: must be excluded
            sample_row(2, true, true),  // valid with targets
            sample_row(3, true, false), // valid tail row with NULL targets
        ];

        let report = export_parquet_snapshot(&rows, &path, false).expect("export should succeed");
        assert_eq!(report.rows_exported, 2);
        assert_eq!(report.rows_with_targets, 1);
        assert_eq!(report.tail_rows_null_targets, 1);

        // Second export without overwrite must fail (immutability)
        let err = export_parquet_snapshot(&rows, &path, false)
            .expect_err("immutable snapshot must reject overwrite");
        assert!(err.to_string().contains("immutable"));

        // Read back Parquet and verify schema & values
        let file = File::open(&path).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap();
        let batches: Vec<RecordBatch> = reader.map(|b| b.unwrap()).collect();
        assert_eq!(batches.len(), 1);
        let batch = &batches[0];
        assert_eq!(batch.num_rows(), 2);
        assert_eq!(batch.num_columns(), 44); // timestamp + version + 38 features + 3 targets + is_valid_row

        let target_dir = batch
            .column_by_name("target_dir_5d")
            .unwrap()
            .as_any()
            .downcast_ref::<Int16Array>()
            .unwrap();
        assert!(!target_dir.is_null(0));
        assert_eq!(target_dir.value(0), 1);
        assert!(target_dir.is_null(1));

        let _ = fs::remove_dir_all(&dir);
    }
}

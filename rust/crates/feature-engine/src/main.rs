use clap::Parser;
use feature_engine::{audit_gate2, compute_feature_set_v1, db, FEATURE_SET_VERSION};
use shared_types::{AppConfig, AuditStatus};
use tracing::{error, info};
use tracing_subscriber::EnvFilter;
use uuid::Uuid;

#[derive(Debug, Parser)]
#[command(
    name = "feature-engine",
    about = "Point-in-Time feature engineering and Gate 2 auditor for NVDA Quant Engine"
)]
struct Cli {
    /// Dry-run mode: compute and audit Gate 2 without writing to engineered_features.
    #[arg(long, default_value_t = false)]
    dry_run: bool,
}

#[tokio::main]
async fn main() -> std::process::ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let config = match AppConfig::from_env() {
        Ok(cfg) => cfg,
        Err(e) => {
            error!("configuration error: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };

    let pool = match db::connect_pool(&config.database_url).await {
        Ok(p) => p,
        Err(e) => {
            error!("database connection failed: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };

    let run_id = Uuid::new_v4();
    let module = format!("feature-engine:{FEATURE_SET_VERSION}");
    info!(%run_id, %module, dry_run = cli.dry_run, "starting feature-engine run");

    if !cli.dry_run {
        if let Err(e) = db::record_audit_start(&pool, run_id, &module).await {
            error!("failed recording audit start: {e}");
            return std::process::ExitCode::FAILURE;
        }
    }

    let inputs = match db::load_feature_inputs(&pool).await {
        Ok(inp) => inp,
        Err(e) => {
            error!("failed loading raw tables: {e}");
            if !cli.dry_run {
                let _ = db::record_audit_finish(
                    &pool,
                    run_id,
                    &module,
                    AuditStatus::Failed,
                    0,
                    0,
                    &[],
                    &format!("failed loading raw inputs: {e}"),
                )
                .await;
            }
            return std::process::ExitCode::FAILURE;
        }
    };

    let output = match compute_feature_set_v1(&inputs) {
        Ok(out) => out,
        Err(e) => {
            error!("feature computation failed: {e}");
            if !cli.dry_run {
                let _ = db::record_audit_finish(
                    &pool,
                    run_id,
                    &module,
                    AuditStatus::Failed,
                    0,
                    0,
                    &[],
                    &format!("feature computation failed: {e}"),
                )
                .await;
            }
            return std::process::ExitCode::FAILURE;
        }
    };

    let report = audit_gate2(&inputs, &output);
    info!(
        passed = report.passed,
        total_rows = report.total_rows,
        warmup_rows = report.warmup_rows,
        valid_rows = report.valid_rows,
        valid_rows_with_targets = report.valid_rows_with_targets,
        tail_rows_null_targets = report.tail_rows_null_targets,
        pit_macro_violations = report.pit_macro_violations,
        pit_fundamental_violations = report.pit_fundamental_violations,
        pit_counterfactual_checks = report.pit_counterfactual_checks,
        pit_counterfactual_mismatches = report.pit_counterfactual_mismatches,
        anomalies = report.anomalies.len(),
        "Gate 2 audit completed"
    );

    if !report.passed {
        error!("Gate 2 audit FAILED; aborting write to engineered_features");
        if !cli.dry_run {
            let _ = db::record_audit_finish(
                &pool,
                run_id,
                &module,
                AuditStatus::Failed,
                report.total_rows as i64,
                report.invalid_post_warmup_rows as i64,
                &report.anomalies,
                "Gate 2 audit failed; engineered_features not updated",
            )
            .await;
        }
        return std::process::ExitCode::FAILURE;
    }

    if cli.dry_run {
        info!("dry-run enabled: skipping DB upsert and pipeline_audit_log write");
        println!("{}", serde_json::to_string_pretty(&report).unwrap_or_default());
        return std::process::ExitCode::SUCCESS;
    }

    let upserted = match db::upsert_engineered_features(&pool, &output.rows).await {
        Ok(count) => count,
        Err(e) => {
            error!("failed upserting engineered_features: {e}");
            let _ = db::record_audit_finish(
                &pool,
                run_id,
                &module,
                AuditStatus::Failed,
                0,
                0,
                &report.anomalies,
                &format!("failed upserting engineered_features: {e}"),
            )
            .await;
            return std::process::ExitCode::FAILURE;
        }
    };

    let summary = format!(
        "Gate 2 PASSED ({FEATURE_SET_VERSION}): total={}, warmup={}, valid={}, valid_with_targets={}, tail_null_targets={}, pit_checks={}/{} ok, eps_surprise_proxy_rows={}, upserted={}",
        report.total_rows,
        report.warmup_rows,
        report.valid_rows,
        report.valid_rows_with_targets,
        report.tail_rows_null_targets,
        report.pit_counterfactual_checks - report.pit_counterfactual_mismatches,
        report.pit_counterfactual_checks,
        report.eps_surprise_from_prior_year_proxy,
        upserted
    );

    if let Err(e) = db::record_audit_finish(
        &pool,
        run_id,
        &module,
        AuditStatus::Success,
        upserted as i64,
        report.invalid_post_warmup_rows as i64,
        &report.anomalies,
        &summary,
    )
    .await
    {
        error!("failed recording audit finish: {e}");
        return std::process::ExitCode::FAILURE;
    }

    info!(upserted, "feature-engine completed successfully");
    println!("{}", serde_json::to_string_pretty(&report).unwrap_or_default());
    std::process::ExitCode::SUCCESS
}

use std::error::Error;
use unievent_evidence::{LossLedger, IncidentId};
fn message(error: &impl Error) -> String { error.to_string() }
#[test]
fn ledger_restore_errors_implement_error() {
    let ledger = LossLedger::new();
    let id = IncidentId { acq: ledger.acquisition(), branch: ledger.branch_id(), n: 1 };
    let error = LossLedger::restore(ledger.acquisition(), ledger.branch_id(), 0, vec![], vec![], vec![id]).unwrap_err();
    assert!(message(&error).contains("partition"));
}

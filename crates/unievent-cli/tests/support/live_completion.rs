// Reserve the complete finite fixture control history before the receiver can run.
// Each frame contributes two controls; startup and terminal records need eight more.
pub fn control_credits(frames: usize) -> usize { 2 * frames + 8 }

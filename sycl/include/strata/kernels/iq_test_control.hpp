#pragma once

namespace strata::kernels {

// Port-local per-column/per-entry control for the SYCL parity harness.
void iq_set_old_kernels(bool old);
bool iq_old_kernels();

}  // namespace strata::kernels

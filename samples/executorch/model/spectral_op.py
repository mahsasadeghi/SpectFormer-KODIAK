import torch
from torch.library import Library, impl

# Define the library
spectral_lib = Library("specformer", "DEF")

# Op: takes input tensor, complex_weight tensor, h, w dims -> returns tensor
spectral_lib.define(
    "spectral_gating(Tensor input, Tensor weight, int h, int w) -> Tensor"
)

# Python implementation - identity during export, real FFT runs in C at runtime
@impl(spectral_lib, "spectral_gating", dispatch_key="CompositeExplicitAutograd")
def spectral_gating_impl(x: torch.Tensor, weight: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return x  # identity — C kernel handles real FFT on Saturn RVV

# Out variant (required by ExecuTorch)
spectral_lib.define(
    "spectral_gating.out(Tensor input, Tensor weight, int h, int w, *, Tensor(a!) output) -> Tensor(a!)"
)

@impl(spectral_lib, "spectral_gating.out", dispatch_key="CompositeExplicitAutograd")
def spectral_gating_out_impl(x: torch.Tensor, weight: torch.Tensor, h: int, w: int, *, out: torch.Tensor) -> torch.Tensor:
    out.copy_(x)
    return out

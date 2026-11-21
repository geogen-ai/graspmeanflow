"""Model-agnostic α-Flow inference utilities.

Subpackage exposes two-mode samplers (ODE Euler integration + consistency
re-noise) for both quaternion and rotation-matrix state conventions.
Each sampler takes a `model_fn` callback so it doesn't depend on any
specific model architecture (IPA-based, VN-based, toy MLP all work).
"""

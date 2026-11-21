"""SE(3) MeanFlow loss functions.

Added for consistency with `se3meanflow/utilities/` and `se3meanflow/models/`,
which are both regular packages; without it `se3meanflow.loss` was an implicit
namespace package.

Kept empty on purpose: importing the loss modules eagerly here would make every
`se3meanflow.loss.*` import pull in all of them.
"""

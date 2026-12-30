# Reject non-finite gradients in ad.gradcheck

Proposed fix for [issue #1](https://github.com/dibyendumajumdar/ravi-torch7-autodiff/issues/1).
Only the comparison in [gradcheck.lua](gradcheck.lua) changes. The derivative of
`norm` and restoring inputs when the user's function throws are separate issues.

## Why the check passes

The checker compares each analytical derivative with a central difference.
It divides the absolute difference by the largest of 1 and the two derivative
magnitudes. A NaN derivative gives a NaN error. An infinite derivative can
produce the same result when the checker divides infinity by infinity.
`math.max(maxError, NaN)` can keep the previous maximum, even if it is zero.
Checking only the final maximum misses the bad element.

## Reproducer independent of norm

Run this with the package installed. The first column is true for a bad
backward rule and false for a bad positive perturbation. The remaining
columns are the injected value, success flag, maximum error and restored
second input element. The first element always has a correct derivative.

```lua
local ad = require 'autodiff'
local function check(bad, inBackward)
   local function forward(x)
      local y = x:clone()
      if not inBackward and x[2] > 0 then y[2] = bad end
      return y
   end
   local function backward(g)
      local dx = g:clone()
      if inBackward then dx[2] = bad end
      return dx
   end
   local function f(x)
      return ad.Variable.apply('identity', forward, 'grad', {backward}, x):sum()
   end
   local t = torch.DoubleTensor{0, 0}
   local ok, err = ad.gradcheck(f, {t})
   print(inBackward, bad, ok, err, t[2])
end
for _, bad in ipairs{0/0, math.huge, -math.huge} do
   check(bad, true)
   check(bad, false)
end
```

Before the fix all six cases returned `true, 0` on Debian under WSL with Lua
5.5, Ravi interpreted and Ravi JIT auto. The installed gradcheck.lua matched
the working tree. Each case should return `false, math.huge` and leave t[2] at zero.

## Proposed behavior

Keep the two results `ok, maxError`. Use positive infinity to signal that
there is no finite error estimate. This keeps the error numeric for callers
that format or compare it. Return false directly, even if the caller set
the tolerance to infinity. A non-finite derivative is a failed comparison,
so callers can handle it like any other failed check without catching an exception.

Define a local helper at file scope. The ordered comparisons reject NaN and
both infinities in Lua and Ravi.

```lua
local function finite(x)
   return x > -math.huge and x < math.huge
end
```

In the existing loop over elements of selected inputs, keep the two evaluations
and `flat[k] = orig` in their current order. Immediately after restoration,
use the following comparison.

```lua
local numeric = (plus - minus) / (2 * eps)
local a = analytic[k]
if not finite(a) or not finite(numeric) then
   return false, math.huge
end
local scale = math.max(1, math.abs(numeric), math.abs(a))
local err = math.abs(numeric - a) / scale
if not finite(err) then
   return false, math.huge
end
maxError = math.max(maxError, err)
```

Checking the computed derivative catches overflow even when both evaluations
are finite. The last guard also covers overflow in the subtraction of two
finite derivatives of opposite signs. Stop at the first invalid comparison.
At this point the input element and recording state have both been restored.
No extra tensor copies or passes are needed.

For finite errors, continue scanning and return `maxError <= tolerance, maxError`
as today. Preserve `opt.only`, the zero gradient for unused inputs, the default
step and tolerance, and support for model parameters. Do not scan unselected
gradients. Document the failure result in the gradcheck header and README
when implementing the change.

## Regression plan

Add tests beside `tests.gradcheckDetectsWrongRule` in [test/test.lua](test/test.lua).

1. Turn the six cases above into assertions on both results. Check the original
   tensor after each call. Repeat with a bad negative perturbation and with a
   parameter Variable to exercise restoration of caller-owned data.
2. Use finite forward results of opposite signs and magnitude 1e308 at the
   two perturbations. The central difference overflows and must fail.
3. Select only the valid input of a two-input function with a bad backward
   rule for the other parameter. Expect success. Select both and expect failure.
4. Keep the existing correct and incorrect square rules. For a finite identity
   with a backward multiplier of 1.01, check that the same error (about
   0.009901) passes with tolerance 0.02 and fails with tolerance 0.005.
5. Run the focused tests before and after the change, then the full autodiff
   suite on Debian and Windows with Lua 5.5, Ravi interpreted and Ravi JIT auto.
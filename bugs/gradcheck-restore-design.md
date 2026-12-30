# Restore the perturbed input when gradcheck raises an error

Proposed fix for [issue #3](https://github.com/dibyendumajumdar/ravi-torch7-autodiff/issues/3).
The change belongs in [gradcheck.lua](../gradcheck.lua). A caller that catches
an error from a numerical evaluation should see the original input values,
the previous recording state and the same Lua error object.

## Reproducer

This exercises both signs on the second element, after the first element
has already been checked. A table as the error object lets us check identity.

```lua
local ad = require 'autodiff'
for _, parameter in ipairs{false, true} do
   for _, sign in ipairs{1, -1} do
      local t = torch.DoubleTensor{2, 1}
      local input = parameter and ad.nn.parameter(t) or t
      local marker = {}
      local function f(x)
         if sign * (x.data[2] - 1) > 0 then error(marker, 0) end
         return x:sum()
      end
      local before = ad.isRecording()
      local ok, err = pcall(ad.gradcheck, f, {input})
      print(parameter, sign, ok, err == marker, ad.isRecording() == before, t[2])
   end
end
```

At revision `d37e7f7` on Windows Lua 5.5 and Ravi, both kinds of input give
the following results.

| Perturbation | ok | Same error | Recording restored | Actual t[2] | Expected t[2] |
| --- | --- | --- | --- | --- | --- |
| Positive | false | true | true | 1.000001 | 1 |
| Negative | false | true | true | 0.999999 | 1 |

## Cause

The flat view shares storage with the caller's tensor. For a parameter,
this is the storage used by the model itself. The existing local function
`value` protects the call to `f` and restores `state.recording` before
rethrowing an error. That rethrow skips `flat[k] = orig` in the calling loop.
An error in `scalar(r)` can bypass the same assignment.

## Proposed change

Keep `value` responsible for recording and scalar conversion. Define the
following local function once per gradcheck call, after `value` and outside
both loops. It captures `eps`, `plain` and `value`.

```lua
local function evaluatePair(flat, k, orig)
   flat[k] = orig + eps
   local plus = value(table.unpack(plain))
   flat[k] = orig - eps
   local minus = value(table.unpack(plain))
   return plus, minus
end
```

Replace the perturbations in the inner loop with one protected call and
one unconditional restoration.

```lua
local orig = flat[k]
local ok, plus, minus = pcall(evaluatePair, flat, k, orig)
flat[k] = orig
if not ok then error(plus, 0) end
local numeric = (plus - minus) / (2 * eps)
```

On failure the second result of `pcall` is the error object from either
evaluation. Rethrowing it with level zero preserves table identity and avoids
adding another source location to string errors. A failed positive evaluation
immediately skips the negative one. On success each result has already been
reduced to a scalar before the next write, which matters when the returned
tensor aliases the input.

This adds one protected call per checked element. It needs no tensor copy
and allocates no closure inside the loop. Keeping the existing inner protection
preserves the exact scope in which recording is disabled. The outer protection
also covers argument unpacking and scalar conversion. Restore the saved value
by assignment to avoid rounding errors from reversing the perturbation.

The analytical pass, input selection, finite-error calculation and tolerance
stay unchanged. A callback error still propagates. A non-finite derivative
still returns `false, math.huge` under [issue #1](gradcheck-design.md).
The guarantee covers the checker's own perturbation. It does not undo arbitrary
changes made by the callback, restore old parameter gradients, or handle a
callback that invalidates the tensor's storage.

## Regression plan

Add focused tests alongside `tests.gradcheckNonFinite` in
[test/test.lua](../test/test.lua).

1. Convert the four cases above into assertions. Save a clone before the call.
   Require exact equality of both elements afterwards, including the parameter's
   data and the original tensor. Assert that the outer call failed, the marker
   is identical and `ad.isRecording()` equals its saved value.
2. Count calls to `f`. Expect four for a positive failure and five for a negative
   failure, counting the analytical call and both probes of the first element.
   Check that recording is off inside each numerical call.
3. Include a string error raised with `error('probe failed', 0)` and compare
   the caught message exactly. Exercise a model-style closure that reads its
   parameter directly, ignoring the arguments passed to it.
4. After catching the error, run a successful sum check on the same input.
   Require a passing result within tolerance and unchanged input. Keep the
   existing non-finite, selective and finite-tolerance tests passing.
5. Verify the restoration assertions fail before the fix. Run the focused
   tests and full suite afterwards on Windows and Debian under WSL with
   Lua 5.5, Ravi interpreted and Ravi JIT auto.
# Zero components in fractional norm gradients

Proposed fix for [issue #2](https://github.com/dibyendumajumdar/ravi-torch7-autodiff/issues/2).
Change only the backward rule for `1 < p < 2` in [rules.lua](../rules.lua).
The expected derivative at a zero component is zero when the norm of the
whole tensor or the corresponding slice is positive. An entirely zero
vector has no unique norm gradient. Choosing a convention for that case
is outside this issue.

## Reproduce both paths

```lua
local ad = require 'autodiff'
local function variable(t)
   return ad.variable(t, {requiresGrad = true})
end
local x = variable(torch.DoubleTensor{0, 1})
x:norm(1.5):backward()
print(x.grad[1], x.grad[2])

local m = variable(torch.DoubleTensor{{0, -4, 1}, {1, 0, 0}})
m:norm(1.5, -1):backward(torch.DoubleTensor{{3}, {-2}})
print(m.grad)
```

On Windows Ravi at `7fab861`, the first gradient is (NaN, 1). In the matrix,
all three zero entries produce NaN. The expected results are (0, 1) and

```text
 0    -2c    c
-2      0    0
```

Here `c = 3 / 9^(1/3)`. The first row has sum of absolute powers
`4^1.5 + 1 = 9`. The second row has norm 1. The unequal upstream gradients
3 and -2 check that each row uses its own scale.

With the matrix above, `ad.gradcheck` at this revision returns
`false, math.huge` for both `v:norm(p)` and `v:norm(p, -1):sum()` at
p = 1.25, 1.5 and 1.75. The [issue #1 check](gradcheck-design.md) detects
the bad gradients without any changes to the checker.

## Cause and proposed change

For a positive p-norm N and incoming gradient g, each component contributes

```text
dL/dx[i] = g * sign(x[i]) * abs(x[i])^(p-1) / N^(p-1).
```

Both paths currently form `x * abs(x)^(p-2)` element by element. At a
nonzero x this is algebraically equivalent to the numerator above. At
zero the negative exponent produces infinity, then multiplication by zero
produces NaN. In the signed-power form the exponent is positive, so a zero
component gives zero directly. No epsilon or masking is required.

Add a local helper immediately before `grad.norm` to keep the two paths
consistent. The proposed Lua is

```lua
local function normNumerator(x, p)
   if p > 1 and p < 2 then
      return torch.sign(x):cmul(torch.abs(x):pow(p - 1))
   end
   return torch.cmul(x, torch.pow(torch.abs(x), p - 2))
end
```

The in-place operations act on fresh sign and absolute-value tensors.
They leave the saved input intact. Keep the existing fast paths for
p = 1 and p = 2 (including the default). Replace only the final return
in each branch with the corresponding expression below.

```lua
-- Whole tensor
return normNumerator(x, p):mul(s / ans ^ (p - 1))

-- Along a dimension
return normNumerator(x, p):cmul(torch.cdiv(ge, torch.pow(ae, p - 1)))
```

This preserves dimension normalization, expansion of the upstream gradient
and norm, and the existing arithmetic for other powers. The forward operation,
public API and gradient checker stay unchanged.

## Regression plan

Add deterministic cases beside the existing norm checks in
[test/test.lua](../test/test.lua). Use DoubleTensor for central differences.

1. Assert the exact (0, 1) gradient from the vector reproducer. For the matrix,
   check all six entries against the explicit values above within 1e-12 and
   require exact zeros at the three zero positions. Verify the input is unchanged.
2. For p = 1.25, 1.5 and 1.75, use the existing `check` helper on the matrix
   with `v:norm(p)`, `v:norm(p, 2):sum()` and `v:norm(p, -1):sum()`.
   Every row has positive norm. The analytical assertions and numerical
   comparisons must expose the bug before the fix and pass afterwards.
3. Use the same mixed-sign matrix at p = 1, 2 and 3 to check compatibility.
   For p = 1 assert the existing sign convention directly at zero, where
   the absolute value has no unique derivative. Retain the default norm tests.
4. Run the focused cases and full autodiff suite on Windows and Debian (WSL)
   with Lua 5.5, Ravi interpreted and Ravi JIT auto.
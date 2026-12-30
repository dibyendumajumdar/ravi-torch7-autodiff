# ravi-torch7-autodiff

Automatic differentiation for Lua Torch with a PyTorch-like interface: tensors that
remember how they were computed, and `backward()`.

It is part of the [Suravi](https://github.com/dibyendumajumdar/Suravi) distribution and runs
on Lua 5.5 and on Ravi. It needs only the `torch` package.

**Status: work in progress.** What is here now is the core: the `Variable` class, the
gradient rules, `backward()` and the numerical gradient check. Modules (`nn`), optimizers
and broadcasting are not written yet. The design and the plan are in
[autodiff-design.md](https://github.com/dibyendumajumdar/Suravi/blob/master/Documentation/autodiff-design.md).

## Example

```lua
local ad = require 'autodiff'

local x = ad.variable(torch.Tensor{1, 2, 3}, {requiresGrad = true})
local loss = x:cmul(x):sum()      -- the sum of the squares
loss:backward()
print(x.grad)                     -- 2, 4, 6
```

## What there is

| | |
|---|---|
| `ad.variable(t [, {requiresGrad = true}])` | A Variable from a tensor or a number. |
| `x.data`, `x.grad`, `x.requiresGrad` | The tensor, the gradient (after `backward`), and whether a gradient is computed. |
| `x:sum()`, `x:cmul(y)`, `x:view(2, 3)` ... | The Torch functions as methods. With a gradient rule they never change `x`: `x:add(y)` gives a new Variable. |
| `x + y`, `x - y`, `x * y`, `x / y`, `x ^ y`, `-x` | Operators. As in Torch7, `*` between two tensors is the matrix product; use `cmul` for the product of the elements. |
| `x[i]`, `x[{ {1, 2}, {} }]`, `x[mask]` | Indexing, with gradient. |
| `ad.torch.cat({a, b}, 1)`, `ad.torch.zeros(2, 3)` ... | The functions of the `torch` table, for Variables. The global `torch` table is not changed. |
| `loss:backward([gradient] [, {retainGraph = true}])` | Adds the gradient of `loss` to the `grad` field of every leaf Variable that requires one. The graph is freed afterwards unless `retainGraph` is given. |
| `x:zeroGrad()` | Sets the gradient to zero. Gradients add up over calls of `backward`. |
| `x:detach()` | A Variable with the same tensor and no history. |
| `x:item()` | The number in a Variable with one element. |
| `ad.noGrad(fn, ...)` | Runs `fn` without recording operations. |
| `ad.gradcheck(f, {tensors} [, opt])` | Compares the gradients of `f` with numerical ones; returns `ok, maxError`. |

Functions with a gradient rule: `abs add baddbmm bmm cat cdiv clamp clone cmax cmin cmul
contiguous cos cosh cpow div double exp expand expandAs float gather ger index inverse log
log1p long max mean min mul narrow pow repeatTensor reshape select sigmoid sin sinh sqrt
squeeze sum t tan tanh transpose typeAs view viewAs`.

Functions without a gradient, whose result is a Variable that needs none: `lt le gt ge eq ne
all any floor ceil round sign`.

Any other Torch function can be called on a Variable that does not require a gradient (or
inside `ad.noGrad`). On one that does, it is an error: nothing is differentiated silently
wrong. The same holds for `x[k] = v`.

## Building and testing

The package is built with CMake as the other Torch packages of Suravi. To run the tests:

```
lua -e "require 'autodiff' autodiff.test()"
```

If the `autograd` package is installed, one test compares the gradients with those of
`autograd`.

## Licence

Apache License 2.0. The gradient rules are derived from
[torch-autograd](https://github.com/twitter/torch-autograd), Copyright 2015 Twitter, Inc.;
see [NOTICE](NOTICE).

# ravi-torch7-autodiff

Automatic differentiation for Lua Torch with a PyTorch-like interface: tensors that
remember how they were computed, and `backward()`.

It is part of the [Suravi](https://github.com/dibyendumajumdar/Suravi) distribution and runs
on Lua 5.5 and on Ravi. It needs only the `torch` package.

**Status: work in progress.** What is here now is the core: the `Variable` class, the
gradient rules, broadcasting, `backward()` and the numerical gradient check. Modules (`nn`)
and optimizers are not written yet. The design and the plan are in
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
| `x + y`, `x - y`, `x * y`, `x / y`, `x ^ y`, `-x` | Operators. As in Torch7, `*` between two tensors is the matrix product; use `cmul` for the product of the elements. `+`, `-`, `/` and `^` broadcast. |
| `x[i]`, `x[{ {1, 2}, {} }]`, `x[mask]` | Indexing, with gradient. |
| `x[k] = v` | Assignment, with gradient, for a Variable that is a result. It copies the tensor each time, so it is slow in a loop. On a leaf that requires a gradient it is an error. |
| `ad.torch.cat({a, b}, 1)`, `ad.torch.zeros(2, 3)` ... | The functions of the `torch` table, for Variables. The global `torch` table is not changed. |
| `loss:backward([gradient] [, {retainGraph = true}])` | Adds the gradient of `loss` to the `grad` field of every leaf Variable that requires one. The graph is freed afterwards unless `retainGraph` is given. |
| `x:zeroGrad()` | Sets the gradient to zero. Gradients add up over calls of `backward`. |
| `x:detach()` | A Variable with the same tensor and no history. |
| `x:item()` | The number in a Variable with one element. |
| `ad.noGrad(fn, ...)` | Runs `fn` without recording operations. |
| `ad.installGlobal()`, `ad.uninstallGlobal()` | Make the functions of the global `torch` table accept Variables (`torch.sum(x)`), and undo it. See below. |
| `ad.gradcheck(f, {tensors} [, opt])` | Compares the gradients of `f` with numerical ones; returns `ok, maxError`. |

Functions with a gradient rule (77): `abs add baddbmm bmm cat cdiv cinv clamp clone cmax cmin
cmul contiguous cos cosh cpow csub cumsum div dot double erf erfc exp expand expandAs expm1
float gather ger index inverse lgamma log log10 log1p log2 long maskedFill maskedSelect max
mean min mm mul mv narrow neg norm permute pow repeatTensor reshape rsqrt select sigmoid sin
sinh sort sqrt squeeze std sub sum t take tan tanh topk transpose tril triu typeAs unsqueeze
var view viewAs`. Some notes:

* `add(x, number, y)` is `x + number * y`; `pow` takes a number or a tensor as the exponent.
* `x:maskedFill(mask, value)` returns a changed copy (the Torch method changes its tensor). The
  mask is broadcast, so a `T x T` mask can be applied to a `B x H x T x T` tensor.
* `x:unsqueeze(dim)` puts in a dimension of size 1. Torch7 has no such function.
* `sort` and `topk` return values and indexes; the values have a gradient.
* `x:split(size [, dim])` and `x:chunk(n [, dim])` return a list of Variables, each with a
  gradient.

Functions without a gradient, whose result is a Variable that needs none: `lt le gt ge eq ne
all any floor ceil round trunc sign multinomial nonzero`.

Any other Torch function can be called on a Variable that does not require a gradient (or
inside `ad.noGrad`). On one that does, it is an error: nothing is differentiated silently
wrong. Functions that change their tensor in place (`zero`, `fill`, `copy`, `resize`
...) are among these: use them inside `ad.noGrad` or on `x.data`.

## Broadcasting

Torch7 tensors must have equal sizes in element-wise operations. On Variables the operators
`+ - / ^`, the functions `add csub sub cmul cdiv cpow pow cmax cmin` and the comparisons
`lt le gt ge eq ne` bring their arguments to a common shape first, by the rule of NumPy and
PyTorch: the shapes are compared from the last dimension backwards; two sizes fit if they are
equal or one of them is 1; a missing dimension counts as 1.

```lua
local w    = ad.variable(torch.randn(3, 4), {requiresGrad = true})
local bias = ad.variable(torch.randn(4), {requiresGrad = true})
local y = w + bias            -- bias is added to every row
```

No data is copied for this. Plain tensors outside autodiff are not affected.

## Negative dimension numbers

Dimensions count from 1 as everywhere in Torch7. A negative number counts from the end: `-1`
is the last dimension. It is accepted by `sum mean max min select narrow index gather
transpose squeeze cat size std var norm cumsum sort topk permute unsqueeze split chunk`.
`select` also takes a negative index: `x:select(-1, -1)` is the
last element along the last dimension.

## The global torch table

By default autodiff changes nothing outside itself. `torch.sum(x)` on a Variable fails with
Torch's own message ("invalid arguments ..."); write `x:sum()` or `ad.torch.sum(x)`.

`ad.installGlobal()` replaces the tensor functions of the `torch` table by ones that accept
Variables, so that code written with `torch.cat`, `torch.sum` and so on works unchanged. Each
of these functions then looks at its arguments on every call, also when it is called from
`nn` or any other package, which costs a little time everywhere. `torch.type`,
`torch.typename`, `torch.isTensor` and `torch.isStorage` are left as they are.
`ad.uninstallGlobal()` puts the original functions back.

## Speed

`test/speed.lua` measures one training step of a two layer network written with `nn`
modules, with `autograd` in direct mode and with Variables. On the development machine
(Debian in WSL, one thread, Lua 5.5; Ravi gives the same picture):

| Batch, layer sizes | `nn` | `autograd` | `autodiff` |
|---|---|---|---|
| 1, 4 - 8 - 2 | 51 us | 353 us | 113 us |
| 16, 32 - 64 - 10 | 83 us | 417 us | 214 us |
| 64, 384 - 1536 - 384 | 12.7 ms | 13.1 ms | 14.1 ms |

With tensors of the size of a small GPT the three are within about 10% of each other: the
time goes into the tensor operations. With tiny tensors the bookkeeping shows: autodiff
needs about twice the time of `nn`, and a third of the time of `autograd`.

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

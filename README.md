# ravi-torch7-autodiff

Automatic differentiation for Lua Torch with a PyTorch-like interface: tensors that
remember how they were computed, and `backward()`.

It is part of the [Suravi](https://github.com/dibyendumajumdar/Suravi) distribution and runs
on Lua 5.5 and on Ravi. It needs only the `torch` package.

It has the `Variable` class with gradient rules for 77 Torch functions, broadcasting and
`backward()`; modules and layers (`ad.nn`), functions (`ad.functional`) and optimizers
(`ad.optim`). It is new and has been used for small models only.

* A worked example, a small GPT that learns to write text character by character, is in
  [ravi-torch7-demos/char-gpt](https://github.com/dibyendumajumdar/ravi-torch7-demos/tree/ravi-distro/char-gpt).
* The same documentation with a table for readers who know PyTorch is in Suravi:
  [t7autodiff.md](https://github.com/dibyendumajumdar/Suravi/blob/master/Documentation/t7autodiff.md).
* How it is built inside, and why, is in the
  [design note](https://github.com/dibyendumajumdar/Suravi/blob/master/Documentation/autodiff-design.md).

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
| `ad.gradcheck(f, {tensors} [, opt])` | Compares the gradients of `f` with numerical ones; returns `ok, maxError`. A non-finite analytical gradient, numerical gradient or comparison error returns `false, math.huge` regardless of tolerance. |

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

## Modules, functions and optimizers

A model is a class derived from `ad.nn.Module`. Parameters and child modules are found from
its fields; nothing has to be registered.

```lua
local ad = require 'autodiff'
local nn, F = ad.nn, ad.functional

local Net, parent = ad.class('Net', nn.Module)

function Net:__init(nIn, nHidden, nClasses)
   parent.__init(self)
   self.hidden = nn.Linear(nIn, nHidden)
   self.norm = nn.LayerNorm(nHidden)
   self.drop = nn.Dropout(0.1)
   self.out = nn.Linear(nHidden, nClasses)
end

function Net:forward(x)
   return self.out(self.drop(F.gelu(self.norm(self.hidden(x)))))
end

local model = Net(6, 16, 3)
local optimizer = ad.optim.AdamW(model:parameters(), {lr = 0.01})

local x = torch.randn(32, 6)                      -- a batch of inputs
local labels = torch.LongTensor(32):random(1, 3)  -- class numbers from 1

model:train()
for step = 1, 100 do
   local loss = F.crossEntropy(model(x), labels)
   optimizer:zeroGrad()
   loss:backward()
   optimizer:step()
end

model:eval()
torch.save('model.t7', model:stateDict())
```

**`ad.class(name [, parent])`** returns a new class and the parent. An object is made by
calling the class, which calls `__init`.

**`ad.nn.Module`**

| | |
|---|---|
| `model(x)` | Calls `model:forward(x)`. |
| `model:parameters()` | The parameters as a list of Variables: every field that is a Variable requiring a gradient, in this module and the modules in its fields. The order is that of the field names. A Variable used in two places (tied weights) is listed once. |
| `model:namedParameters()` | A table from name (`'hidden.weight'`) to Variable, and the list of names in order. |
| `model:numParameters()` | The number of elements in all parameters. |
| `model:children()`, `model:modules()`, `model:apply(fn)` | The modules directly below; this module and all below; call `fn` on each of these. |
| `model:train()`, `model:eval()` | Training or evaluation mode (`model.training`), for dropout. |
| `model:zeroGrad()` | Sets the gradients of all parameters to zero. |
| `model:float()`, `model:double()`, `model:type(name)` | Convert all Variables in the fields. |
| `model:stateDict()` | A table from name to the tensor of each parameter, for `torch.save`. |
| `model:loadStateDict(t [, strict])` | Copies such a table into the parameters. Names and sizes must agree; with `strict = false` missing names are left alone. |

`ad.nn.parameter(tensor)` makes a Variable that requires a gradient. A Variable that does not
(a mask, say) can be kept in a field too: it is converted by `type` but is not a parameter
and is not saved by `stateDict`.

**Layers**

| | |
|---|---|
| `nn.Linear(nIn, nOut [, {bias = false}])` | `x * weight^T + bias`; `weight` is `nOut x nIn` as in PyTorch. The input has `nIn` in its last dimension. |
| `nn.Embedding(n, size)` | `forward(indexes)` gives the rows with these numbers (from 1); the result has the size of `indexes` plus one dimension. |
| `nn.LayerNorm(size [, {eps = 1e-5, bias = false}])` | Normalises along the last dimension. |
| `nn.Dropout(p)` | Active in training mode. |
| `nn.ReLU()`, `nn.GELU([ 'tanh' ])`, `nn.Tanh()`, `nn.Sigmoid()` | |
| `nn.Sequential(m1, m2, ...)` | Calls the modules in order. `seq[i]`, `#seq`, `seq:add(m)`. |
| `nn.ModuleList(m1, ...)` or `nn.ModuleList{...}` | A list of modules without `forward`. |
| `nn.clipGradNorm(parameters, maxNorm)` | Scales the gradients if their norm is above `maxNorm`; returns the norm. |

**`ad.functional`**: `relu`, `tanh`, `sigmoid`, `gelu(x [, 'tanh'])`, `softmax(x [, dim])`,
`logSoftmax(x [, dim])`, `crossEntropy(logits, targets [, {reduction = 'mean'}])`,
`nllLoss(logProbabilities, targets [, opt])`, `mseLoss(input, target [, opt])`,
`linear(x, weight [, bias])`, `embedding(weight, indexes)`,
`layerNorm(x [, weight [, bias [, eps]]])`, `dropout(x, p [, training])`.
The classes are in the last dimension of `logits`, of any number of dimensions; `targets`
holds class numbers from 1. `reduction` is `'mean'`, `'sum'` or `'none'`.

**`ad.optim`**

| | Options and defaults |
|---|---|
| `optim.SGD(params, opt)` | `lr = 0.01, momentum = 0, dampening = 0, weightDecay = 0, nesterov = false` |
| `optim.Adam(params, opt)` | `lr = 0.001, betas = {0.9, 0.999}, eps = 1e-8, weightDecay = 0` (added to the gradient) |
| `optim.AdamW(params, opt)` | the same with `weightDecay = 0.01`, applied to the weights directly |

`optimizer:step()` updates the parameters from their gradients; `optimizer:zeroGrad()` sets
the gradients to zero; `optimizer:setLr(lr)` changes the learning rate. `params` is a list of
Variables, or a list of groups with their own options:

```lua
local optimizer = ad.optim.AdamW({
   { params = weights, weightDecay = 0.1 },
   { params = biases,  weightDecay = 0 },
}, {lr = 3e-4})
```

An option with an unknown name is an error.

**Modules of the Torch7 `nn` package.** `ad.nn.wrap(m)` makes a module of the `nn` package,
or a whole `nn.Sequential`, usable as a module here, for layers that have no rule in autodiff
(convolutions, pooling, batch normalisation):

```lua
local tnn = require 'nn'     -- the Torch7 package, under a name that is not taken by ad.nn
local conv = ad.nn.wrap(tnn.Sequential()
   :add(tnn.SpatialConvolution(3, 16, 3, 3))
   :add(tnn.ReLU())
   :add(tnn.SpatialMaxPooling(2, 2)))
local h = conv(images)          -- a Variable; conv:parameters() are the weights of the nn modules
```

It takes one tensor and gives one tensor. To the engine it is a single operation whose
gradient comes from the module's own `backward`. A module that draws random numbers in
`forward` (such as `nn.Dropout`) must not be called twice inside one wrapped computation
that is differentiated; use `ad.nn.Dropout` outside the wrapper.

`ad.gradcheck(f, model:parameters())` checks the gradients of a model's parameters; `f` then
takes no notice of its arguments and calls the model.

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

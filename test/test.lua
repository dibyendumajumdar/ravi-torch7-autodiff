-- Tests of autodiff. Run with: lua -e "require 'autodiff' autodiff.test()"
local ad = require 'autodiff'
local T = ad.torch

local tester = torch.Tester()
local tests = torch.TestSuite()

local function V(t, requiresGrad)
   return ad.variable(t, { requiresGrad = requiresGrad ~= false })
end

-- checks the gradients of f at the given tensors against numerical ones
-- Random constants made inside f are the same on every call of f: the generator is set to
-- the same seed before each call.
local function check(name, f, inputs, opt)
   local seed = torch.random()
   local ok, err = ad.gradcheck(function(...)
      torch.manualSeed(seed)
      return f(...)
   end, inputs, opt)
   torch.manualSeed(seed + 1)
   tester:assert(ok, string.format('%s: gradient differs from the numerical one by %g', name, err))
end

local function pos(...)   -- positive values, away from 0
   return torch.rand(...):add(0.5)
end

----------------------------------------------------------------------
-- The rules, one by one
----------------------------------------------------------------------

function tests.rulesElementwise()
   local one = {
      exp = torch.randn(3, 4), tanh = torch.randn(3, 4), sinh = torch.randn(3, 4), cosh = torch.randn(3, 4),
      sin = torch.randn(3, 4), cos = torch.randn(3, 4), tan = torch.randn(3, 4):mul(0.3),
      sigmoid = torch.randn(3, 4), abs = pos(3, 4):cmul(torch.Tensor(3, 4):bernoulli():mul(2):add(-1)),
      sqrt = pos(3, 4), log = pos(3, 4), log1p = pos(3, 4),
   }
   for name, x in pairs(one) do
      check(name, function(a) return a[name](a):sum() end, { x })
      check('torch.' .. name, function(a) return T.sum(T[name](a)) end, { x })
   end
end

function tests.rulesArithmetic()
   local x, y = torch.randn(3, 4), torch.randn(3, 4)
   local p, q = pos(3, 4), pos(3, 4)
   check('add', function(a, b) return a:add(b):sum() end, { x, y })
   check('add number', function(a) return a:add(2.5):sum() end, { x })
   check('cmul', function(a, b) return a:cmul(b):sum() end, { x, y })
   check('mul number', function(a) return a:mul(-1.5):sum() end, { x })
   check('div number', function(a) return a:div(3):sum() end, { x })
   check('cdiv', function(a, b) return a:cdiv(b):sum() end, { x, q })
   check('pow number', function(a) return a:pow(3):sum() end, { p })
   check('pow tensor', function(a, b) return T.pow(a, b):sum() end, { p, q })
   check('number pow tensor', function(a) return T.pow(2, a):sum() end, { x })
   check('clamp', function(a) return a:clamp(-0.5, 0.5):cmul(a):sum() end, { x })
   check('cmin', function(a, b) return a:cmin(b):sum() end, { x, y })
   check('cmax', function(a, b) return a:cmax(b):cmul(a):sum() end, { x, y })
   check('cmax number', function(a) return a:cmax(0):cmul(a):sum() end, { x })
end

function tests.rulesOperators()
   local x, y = torch.randn(3, 4), torch.randn(3, 4)
   local q = pos(3, 4)
   check('+', function(a, b) return (a + b):sum() end, { x, y })
   check('-', function(a, b) return (a - b):cmul(a):sum() end, { x, y })
   check('unary -', function(a) return (-a):cmul(a):sum() end, { x })
   check('+ number', function(a) return ((a + 2) + (3 + a)):cmul(a):sum() end, { x })
   check('- number', function(a) return ((a - 2):cmul(5 - a)):sum() end, { x })
   check('* number', function(a) return ((a * 2):cmul(3 * a)):sum() end, { x })
   check('/ number', function(a) return (a / 4):cmul(a):sum() end, { x })
   check('/ tensor', function(a, b) return (a / b):sum() end, { x, q })
   check('number / tensor', function(b) return (2 / b):sum() end, { q })
   check('^ number', function(a) return (a ^ 3):sum() end, { q })
   check('^ tensor', function(a, b) return (a ^ b):sum() end, { q, pos(3, 4) })
   -- * between tensors is the matrix product, as in Torch7
   check('matrix * matrix', function(a, b) return (a * b):cmul(a * b):sum() end, { torch.randn(3, 4), torch.randn(4, 2) })
   check('matrix * vector', function(a, b) return (a * b):cmul(a * b):sum() end, { torch.randn(3, 4), torch.randn(4) })
   check('vector * vector', function(a, b) local d = a * b return d * d end, { torch.randn(4), torch.randn(4) })
   -- numbers
   check('numbers', function(a)
      local s = a:sum()
      return (s * s + 2 * s - s / 3) ^ 2 - (-s)
   end, { torch.randn(3) })
end

function tests.rulesReductions()
   local x = torch.randn(3, 4, 2)
   check('sum', function(a) local s = a:sum() return s * s end, { x })
   check('sum dim', function(a) return a:sum(2):cmul(a:sum(2)):sum() end, { x })
   check('mean', function(a) local s = a:mean() return s * s end, { x })
   check('mean dim', function(a) return a:mean(3):cmul(a:mean(3)):sum() end, { x })
   check('max', function(a) local s = a:max() return s * s end, { x })
   check('min', function(a) local s = a:min() return s * s end, { x })
   check('max dim', function(a) local m = a:max(2) return m:cmul(m):sum() end, { x })
   check('min dim', function(a) local m = a:min(1) return m:cmul(m):sum() end, { x })
   -- max along a dimension also returns the indexes, as a Variable without gradient
   local m, idx = V(x):max(2)
   tester:assert(ad.isVariable(idx) and not idx.requiresGrad, 'indexes of max')
   tester:eq(torch.type(idx.data), 'torch.LongTensor', 'type of the indexes of max')
   tester:assert(m.requiresGrad, 'values of max require a gradient')
end

function tests.rulesShape()
   local x = torch.randn(3, 4)
   local w = torch.randn(2, 6)
   check('view', function(a) return a:view(2, 6):cmul(V(w, false)):sum() end, { x })
   check('view of transpose', function(a) return a:t():contiguous():view(2, 6):cmul(V(w, false)):sum() end, { x })
   check('viewAs', function(a) return a:viewAs(V(w, false)):cmul(V(w, false)):sum() end, { x })
   check('reshape', function(a) return a:reshape(6, 2):cmul(V(w:t(), false)):sum() end, { x })
   check('t', function(a) return a:t():cmul(V(torch.randn(4, 3), false)):sum() end, { x })
   check('transpose', function(a) return a:transpose(1, 3):cmul(V(torch.randn(2, 4, 3), false)):sum() end, { torch.randn(3, 4, 2) })
   check('contiguous', function(a) return a:t():contiguous():cmul(a:t()):sum() end, { x })
   check('clone', function(a) return a:clone():cmul(a):sum() end, { x })
   check('squeeze', function(a) return a:squeeze():cmul(V(torch.randn(3, 4), false)):sum() end, { torch.randn(3, 1, 4) })
   check('expand', function(a) return a:expand(3, 4):cmul(V(x, false)):sum() end, { torch.randn(3, 1) })
   check('expand two dims', function(a) return a:expand(3, 4):cmul(V(x, false)):sum() end, { torch.randn(1, 1) })
   check('expandAs', function(a) return a:expandAs(V(x, false)):cmul(V(x, false)):sum() end, { torch.randn(1, 4) })
   check('repeatTensor', function(a) return a:repeatTensor(2, 3):cmul(V(torch.randn(6, 12), false)):sum() end, { x })
   check('repeatTensor new dim', function(a) return a:repeatTensor(2, 1, 2):cmul(V(torch.randn(2, 3, 8), false)):sum() end, { x })
   check('double and float', function(a) return a:float():double():cmul(a):sum() end, { x }, { tolerance = 1e-3, eps = 1e-3 })
   check('typeAs', function(a) return a:typeAs(V(torch.FloatTensor(1), false)):double():cmul(a):sum() end, { x }, { tolerance = 1e-3, eps = 1e-3 })
end

function tests.rulesIndexing()
   local x = torch.randn(4, 5)
   check('select', function(a) return a:select(1, 2):cmul(a:select(1, 3)):sum() end, { x })
   check('select to number', function(a) local s = a:select(1, 2) return s * s end, { torch.randn(4) })
   check('narrow', function(a) return a:narrow(2, 2, 3):cmul(a:narrow(2, 1, 3)):sum() end, { x })
   check('index', function(a) return a:index(1, torch.LongTensor{ 3, 1, 3 }):cmul(V(torch.randn(3, 5), false)):sum() end, { x })
   check('index dim 2', function(a) return a:index(2, torch.LongTensor{ 5, 5, 2 }):cmul(V(torch.randn(4, 3), false)):sum() end, { x })
   local idx = torch.LongTensor{ { 1, 1 }, { 2, 2 }, { 3, 1 }, { 5, 5 }, { 4, 2 } }
   check('gather with repeated index', function(a) return a:gather(2, idx):cmul(V(torch.randn(5, 2), false)):sum() end, { torch.randn(5, 5) })
   check('gather', function(a) return a:gather(1, torch.LongTensor{ { 1, 4, 2, 2, 3 } }):cmul(V(torch.randn(1, 5), false)):sum() end, { x })
   -- x[k]
   check('x[i]', function(a) return a[2]:cmul(a[3]):sum() end, { x })
   check('x[i][j]', function(a) local s = a[2][3] return s * s + a[1][1] end, { x })
   check('x[{range}]', function(a) return a[{ { 2, 3 }, { 1, 2 } }]:cmul(a[{ { 1, 2 }, { 4, 5 } }]):sum() end, { x })
   local mask = torch.ByteTensor(4, 5):bernoulli()
   mask[1][1] = 1
   check('x[mask]', function(a) local s = a[mask] return s:cmul(s):sum() end, { x })
end

function tests.rulesCat()
   local x, y, z = torch.randn(2, 3), torch.randn(2, 4), torch.randn(2, 1)
   local w = V(torch.randn(2, 8), false)
   check('cat two', function(a, b) return T.cat(a, b, 2):cmul(V(torch.randn(2, 7), false)):sum() end, { x, y })
   check('cat two default dim', function(a, b) return T.cat(a, b):cmul(V(torch.randn(2, 7), false)):sum() end, { x, y })
   check('cat table', function(a, b, c) return T.cat({ a, b, c }, 2):cmul(w):sum() end, { x, y, z })
   check('cat table dim 1', function(a, b) return T.cat({ a, b, a }, 1):cmul(V(torch.randn(6, 3), false)):sum() end, { x, torch.randn(2, 3) })
   -- a table with a Variable that needs no gradient and a plain tensor
   check('cat table mixed', function(a) return T.cat({ a, y, V(z, false) }, 2):cmul(w):sum() end, { x })
end

function tests.rulesLinearAlgebra()
   check('ger', function(a, b) return T.ger(a, b):cmul(V(torch.randn(3, 4), false)):sum() end, { torch.randn(3), torch.randn(4) })
   check('bmm', function(a, b) return T.bmm(a, b):cmul(V(torch.randn(2, 3, 5), false)):sum() end, { torch.randn(2, 3, 4), torch.randn(2, 4, 5) })
   check('baddbmm', function(m, a, b) return T.baddbmm(m, a, b):cmul(V(torch.randn(2, 3, 5), false)):sum() end,
      { torch.randn(2, 3, 5), torch.randn(2, 3, 4), torch.randn(2, 4, 5) })
   check('baddbmm with factors', function(m, a, b) return T.baddbmm(0.5, m, 2, a, b):cmul(V(torch.randn(2, 3, 5), false)):sum() end,
      { torch.randn(2, 3, 5), torch.randn(2, 3, 4), torch.randn(2, 4, 5) }, { only = { 1, 2, 3 } })
   local m = torch.randn(4, 4):add(torch.eye(4):mul(4))
   check('inverse', function(a) return T.inverse(a):cmul(V(torch.randn(4, 4), false)):sum() end, { m })
end

function tests.noGradientFunctions()
   local x = V(torch.randn(3, 4))
   for _, name in ipairs{ 'lt', 'le', 'gt', 'ge', 'eq', 'ne' } do
      local r = x[name](x, 0)
      tester:assert(ad.isVariable(r) and not r.requiresGrad and r.gradFn == nil, name .. ' gives a Variable without gradient')
   end
   for _, name in ipairs{ 'floor', 'ceil', 'round', 'sign' } do
      local r = x[name](x)
      tester:assert(ad.isVariable(r) and not r.requiresGrad, name .. ' gives a Variable without gradient')
      tester:eq(r.data, torch[name](x.data), name .. ' value')
   end
   -- a mask made from a tracked Variable can be used in a differentiable expression
   check('mask', function(a) return a:cmul(a:gt(0):typeAs(a)):cmul(a):sum() end, { torch.randn(3, 4) })
end

function tests.queries()
   local x = V(torch.randn(3, 4))
   tester:eq(x:size():totable(), { 3, 4 }, 'size')
   tester:eq(x:size(2), 4, 'size of a dimension')
   tester:eq(x:dim(), 2, 'dim')
   tester:eq(x:nDimension(), 2, 'nDimension')
   tester:eq(x:nElement(), 12, 'nElement')
   tester:eq(x:type(), 'torch.DoubleTensor', 'type')
   tester:assert(x:isContiguous() == true, 'isContiguous')
   tester:assert(x:isSameSizeAs(V(torch.zeros(3, 4))) == true, 'isSameSizeAs')
   tester:eq(#x, #x.data, 'length is that of the tensor')
   tester:eq(type(x:totable()), 'table', 'totable')
end

----------------------------------------------------------------------
-- Variables and the engine
----------------------------------------------------------------------

function tests.variableBasics()
   local t = torch.randn(2, 3)
   local x = ad.variable(t)
   tester:assert(ad.isVariable(x) and not ad.isVariable(t), 'isVariable')
   tester:assert(x.data == t, 'data is the tensor itself')
   tester:assert(x.requiresGrad == false and x.grad == nil and x.gradFn == nil, 'a plain leaf')
   tester:assert(ad.variable(t, { requiresGrad = true }).requiresGrad, 'requiresGrad in a table')
   tester:assert(ad.variable(t, true).requiresGrad, 'requiresGrad as a boolean')
   tester:assert(ad.variable(x).data == t, 'a Variable from a Variable')
   tester:assert(ad.value(x) == t and ad.value(5) == 5, 'value')
   tester:eq(ad.variable(3.5):item(), 3.5, 'item of a number')
   tester:eq(ad.variable(torch.Tensor{ 7 }):item(), 7, 'item of a tensor with one element')
   tester:assertError(function() return x:item() end, 'item of a larger tensor')
   tester:assertError(function() return ad.variable('a') end, 'a Variable from a string')
   tester:assert(x:isLeaf(), 'isLeaf')

   -- results of operations on Variables that need no gradient have no history
   local y = x:cmul(x):sum()
   tester:assert(ad.isVariable(y) and not y.requiresGrad and y.gradFn == nil, 'no history without requiresGrad')
   tester:eq(y:item(), torch.cmul(t, t):sum(), 'value', 1e-12)
   tester:assertErrorPattern(function() y:backward() end, 'does not require a gradient', 'backward without gradient')

   tester:assert(tostring(V(t)):find('requiresGrad') ~= nil, 'tostring of a tensor Variable')
   tester:assert(tostring(V(t):sum()):find('from sum') ~= nil, 'tostring of a number Variable')
   tester:assert(V(t):sum() < V(t):sum() + 1, 'comparison of number Variables')
end

function tests.backwardBasics()
   local x = V(torch.Tensor{ 1, 2, 3 })
   local y = x:cmul(x):sum()         -- sum of squares
   tester:assert(y.requiresGrad and not y:isLeaf(), 'result requires a gradient')
   y:backward()
   tester:eq(x.grad, torch.Tensor{ 2, 4, 6 }, 'gradient of the sum of squares', 1e-12)
   tester:assert(y.grad == nil, 'a result keeps no gradient')

   -- gradients accumulate until zeroGrad
   local y2 = x:cmul(x):sum()
   y2:backward()
   tester:eq(x.grad, torch.Tensor{ 4, 8, 12 }, 'gradients accumulate', 1e-12)
   x:zeroGrad()
   tester:eq(x.grad, torch.zeros(3), 'zeroGrad')
   x:mul(3):sum():backward()
   tester:eq(x.grad, torch.Tensor{ 3, 3, 3 }, 'after zeroGrad', 1e-12)

   -- the gradient is a tensor of its own
   local a = V(torch.randn(3))
   local s = (a + a):sum()
   s:backward()
   tester:eq(a.grad, torch.Tensor{ 2, 2, 2 }, 'a value used twice', 1e-12)

   -- a leaf that does not require a gradient gets none
   local b = ad.variable(torch.randn(3))
   local c = V(torch.randn(3))
   b:cmul(c):sum():backward()
   tester:assert(b.grad == nil, 'no gradient for a leaf that does not ask for it')
   tester:eq(c.grad, b.data, 'gradient of the other argument', 1e-12)

   -- a number leaf
   local n = ad.variable(2, true)
   local r = n * n * n
   r:backward()
   tester:eq(n.grad, 12, 'gradient of a number leaf', 1e-12)

   -- backward on a leaf
   local l = V(torch.randn(2))
   l:backward(torch.Tensor{ 1, 2 })
   tester:eq(l.grad, torch.Tensor{ 1, 2 }, 'backward on a leaf')
end

function tests.sharedGradients()
   -- x + y hands the same gradient to x and y; a second use of x must not change y's gradient
   local xt, yt = torch.randn(4), torch.randn(4)
   check('shared', function(x, y)
      local s = x + y
      return s:cmul(s):sum() + x:cmul(x):sum() + x:sum()
   end, { xt, yt })
   check('diamond', function(x)
      local a = x:exp()
      local b = a:cmul(a)
      local c = a + b
      return (b:cmul(c) + a):sum()
   end, { torch.randn(3, 2) })
   check('clone and contiguous share', function(x)
      local a = x:clone()
      local b = x:contiguous()
      return (a:cmul(b) + a + b:cmul(b)):sum()
   end, { torch.randn(3, 2) })
   -- the leaf gradient does not share memory with a gradient passed in
   local x = V(torch.randn(3))
   local g = torch.Tensor{ 1, 2, 3 }
   local y = x:clone()
   y:backward(g)
   x.grad:fill(9)
   tester:eq(g, torch.Tensor{ 1, 2, 3 }, 'the gradient passed in is not changed')
end

function tests.backwardOfTensor()
   local x = V(torch.randn(2, 3))
   local y = x:mul(2)
   tester:assertErrorPattern(function() y:backward() end, 'one element', 'backward of a tensor without a gradient')
   y:backward(torch.ones(2, 3):mul(0.5))
   tester:eq(x.grad, torch.ones(2, 3), 'backward with a gradient', 1e-12)
   -- the gradient may be a Variable
   local z = x:mul(3)
   x:zeroGrad()
   z:backward(ad.variable(torch.ones(2, 3)))
   tester:eq(x.grad, torch.ones(2, 3):mul(3), 'backward with a Variable as gradient', 1e-12)
   -- a tensor with one element needs no gradient
   local w = V(torch.randn(4))
   w:sum(1):backward()
   tester:eq(w.grad, torch.ones(4), 'backward of a tensor with one element', 1e-12)
end

function tests.graphIsFreed()
   local x = V(torch.randn(3))
   local h = x:exp()
   local y = h:sum()
   y:backward()
   tester:assertErrorPattern(function() y:backward() end, 'freed', 'second backward')
   tester:assertErrorPattern(function() h:sum():backward() end, 'freed', 'backward through a freed part')

   -- retainGraph
   x = V(torch.Tensor{ 0, 1, 2 })
   y = x:exp():sum()
   y:backward{ retainGraph = true }
   y:backward(nil, { retainGraph = true })
   y:backward()
   tester:eq(x.grad, torch.exp(x.data):mul(3), 'three times through a retained graph', 1e-12)

   -- nothing global keeps the graph: the intermediate results can be collected
   local weak = setmetatable({}, { __mode = 'k' })
   do
      local a = V(torch.randn(100))
      local b = a:exp()
      local c = b:cmul(b)
      local d = c:sum()
      weak[b], weak[c], weak[d] = true, true, true
      d:backward()
   end
   collectgarbage()
   collectgarbage()
   tester:eq(next(weak), nil, 'the intermediate Variables were collected')
end

function tests.noGrad()
   local x = V(torch.randn(3))
   tester:assert(ad.isRecording(), 'recording by default')
   local y, extra = ad.noGrad(function(a)
      tester:assert(not ad.isRecording(), 'not recording inside noGrad')
      return x:cmul(x):sum(), a
   end, 'arg')
   tester:eq(extra, 'arg', 'arguments and results pass through noGrad')
   tester:assert(ad.isVariable(y) and not y.requiresGrad and y.gradFn == nil, 'no history inside noGrad')
   tester:assert(ad.isRecording(), 'recording again after noGrad')

   -- the state is restored after an error, also when nested
   local ok, msg = pcall(ad.noGrad, function()
      ad.noGrad(function() error('inner') end)
   end)
   tester:assert(not ok and tostring(msg):find('inner') ~= nil, 'the error passes through')
   tester:assert(ad.isRecording(), 'recording again after an error')
   ad.noGrad(function()
      ad.noGrad(function() end)
      tester:assert(not ad.isRecording(), 'nested noGrad keeps recording off')
   end)

   -- detach
   local d = x:detach()
   tester:assert(d.data == x.data and not d.requiresGrad, 'detach shares the data')
   local z = (x:cmul(d)):sum()
   z:backward()
   tester:eq(x.grad, x.data, 'no gradient flows through a detached Variable', 1e-12)
end

function tests.inPlaceAndMissingRules()
   local x = V(torch.randn(3))
   -- methods with a rule are out of place
   local before = x.data:clone()
   local y = x:add(1)
   tester:eq(x.data, before, 'add does not change its argument')
   tester:assert(y.data ~= x.data, 'add gives a new tensor')
   -- no rule: an error for a Variable that requires a gradient
   tester:assertErrorPattern(function() x:zero() end, 'in place', 'zero on a tracked Variable')
   tester:assertErrorPattern(function() x:fill(1) end, 'in place', 'fill on a tracked Variable')
   tester:assertErrorPattern(function() x:cumprod() end, 'no gradient rule', 'a function without a rule')
   tester:assertErrorPattern(function() return T.cumprod(x) end, 'no gradient rule', 'the same through autodiff.torch')
   tester:eq(x.data, before, 'the data is unchanged after the errors')
   -- allowed without recording, and on a Variable that needs no gradient
   ad.noGrad(function() x:fill(2) end)
   tester:eq(x.data, torch.Tensor{ 2, 2, 2 }, 'fill inside noGrad')
   local p = ad.variable(torch.zeros(3))
   p:fill(4)
   tester:eq(p.data, torch.Tensor{ 4, 4, 4 }, 'fill on a plain Variable')
   tester:eq(p:cumprod().data, torch.Tensor{ 4, 16, 64 }, 'a function without a rule on a plain Variable')
   tester:eq(x:detach():cumprod().data, torch.Tensor{ 2, 4, 8 }, 'and on a detached one')


   -- an unknown name
   tester:assert(x.noSuchThing == nil, 'an unknown field is nil')
   tester:assertError(function() return x:noSuchMethod() end, 'an unknown method')
   -- a field can be set
   x.name = 'weights'
   tester:eq(x.name, 'weights', 'user field')
end

function tests.torchTable()
   -- the global torch table is not changed
   local x = V(torch.randn(3))
   tester:assertError(function() return torch.sum(x) end, 'torch.sum on a Variable')
   tester:assert(T.sum(x).requiresGrad, 'autodiff.torch.sum')
   -- functions that make tensors
   local z = T.zeros(2, 3)
   tester:assert(ad.isVariable(z) and not z.requiresGrad, 'zeros gives a Variable')
   tester:eq(z.data, torch.zeros(2, 3), 'zeros value')
   tester:eq(T.ones(2).data, torch.ones(2), 'ones')
   tester:assert(ad.isVariable(T.randn(2, 2)), 'randn')
   -- plain tensors are accepted
   local s = T.sum(torch.ones(4))
   tester:eq(s:item(), 4, 'sum of a plain tensor')
   -- other entries of torch come through
   tester:assert(T.Tensor == torch.Tensor and T.LongTensor == torch.LongTensor, 'classes')
   tester:assert(T.isTensor(x) == true and T.isTensor(V(3)) == false, 'isTensor looks at the value of the Variable')
end

function tests.smallNetwork()
   -- a two layer network written with matrices, trained by plain gradient descent
   torch.manualSeed(7)
   local nIn, nHidden, nOut, n = 4, 8, 3, 20
   local W1 = V(torch.randn(nHidden, nIn):mul(0.5))
   local b1 = V(torch.zeros(nHidden, 1))
   local W2 = V(torch.randn(nOut, nHidden):mul(0.5))
   local X = ad.variable(torch.randn(nIn, n))
   local Y = ad.variable(torch.randn(nOut, n))
   local params = { W1, b1, W2 }
   local function loss()
      local h = (W1 * X + b1:expand(nHidden, n)):tanh()
      local d = W2 * h - Y
      return d:cmul(d):mean()
   end
   local first = loss():item()
   local last
   for _ = 1, 200 do
      local l = loss()
      for _, p in ipairs(params) do p:zeroGrad() end
      l:backward()
      ad.noGrad(function()
         for _, p in ipairs(params) do p.data:add(-0.1, p.grad) end
      end)
      last = l:item()
   end
   tester:assert(last < first * 0.5, string.format('the loss went from %g to %g', first, last))
   check('network gradient', function(w1, bb, w2)
      local h = (w1 * X + bb:expand(nHidden, n)):tanh()
      local d = w2 * h - Y
      return d:cmul(d):mean()
   end, { W1.data, b1.data, W2.data })
end

----------------------------------------------------------------------
-- Broadcasting
----------------------------------------------------------------------

function tests.broadcastValues()
   local a, b = torch.randn(3, 4), torch.randn(4)
   local be = b:view(1, 4):expand(3, 4)
   tester:eq((V(a) + V(b)).data, a + be, 'matrix + vector', 1e-12)
   tester:eq((V(b) - V(a)).data, be - a, 'vector - matrix', 1e-12)
   tester:eq((V(a) / V(b)).data, torch.cdiv(a, be), 'matrix / vector', 1e-12)
   tester:eq(V(a):cmul(V(b)).data, torch.cmul(a, be), 'cmul', 1e-12)
   tester:eq(V(a):cmax(V(b)).data, torch.cmax(a, be), 'cmax', 1e-12)
   tester:eq(V(a):gt(V(b)).data, torch.gt(a, be), 'gt')
   tester:eq(V(a):eq(b).data, torch.eq(a, be), 'eq with a plain tensor')
   -- both sides are stretched
   local c, r = torch.randn(3, 1), torch.randn(1, 4)
   local s = V(c) + V(r)
   tester:eq(s:size():totable(), { 3, 4 }, 'column + row: size')
   tester:eq(s.data, c:expand(3, 4) + r:expand(3, 4), 'column + row', 1e-12)
   -- more dimensions
   local t3, m = torch.randn(2, 3, 4), torch.randn(3, 1)
   tester:eq(V(t3):cmul(V(m)).data, torch.cmul(t3, m:view(1, 3, 1):expand(2, 3, 4)), 'three dimensions', 1e-12)
   -- equal sizes are untouched, and a non contiguous argument works
   tester:eq((V(a:t()) + V(torch.ones(3))).data, a:t() + 1, 'non contiguous', 1e-12)
   -- sizes that do not fit
   tester:assertErrorPattern(function() return V(a) + V(torch.randn(3)) end, 'cannot be broadcast', 'sizes that do not fit')
   tester:assertErrorPattern(function() return V(a):cmul(V(torch.randn(2, 4))) end, 'cannot be broadcast', 'sizes that do not fit, cmul')
   -- the arguments are not changed
   tester:eq(b:size():totable(), { 4 }, 'the argument keeps its size')
end

function tests.broadcastGradients()
   local a, v, c, r = torch.randn(3, 4), torch.randn(4), torch.randn(3, 1), torch.randn(1, 4)
   local p, q = pos(3, 4), pos(4)
   check('+', function(x, y) local s = x + y return s:cmul(s):sum() end, { a, v })
   check('+ reversed', function(x, y) local s = y + x return s:cmul(s):sum() end, { a, v })
   check('-', function(x, y) local s = x - y return s:cmul(s):sum() end, { a, c })
   check('- reversed', function(x, y) local s = y - x return s:cmul(s):sum() end, { a, c })
   check('/', function(x, y) return (x / y):sum() end, { a, q })
   check('/ reversed', function(x, y) return (y / x):sum() end, { p, v })
   check('^', function(x, y) return (x ^ y):sum() end, { p, q })
   check('column + row', function(x, y) local s = x + y return s:cmul(s):sum() end, { c, r })
   check('add', function(x, y) local s = x:add(y) return s:cmul(s):sum() end, { a, v })
   check('add with factor', function(x, y) local s = x:add(2.5, y) return s:cmul(s):sum() end, { a, v })
   check('add with factor, same size', function(x, y) local s = T.add(x, -0.5, y) return s:cmul(s):sum() end, { a, torch.randn(3, 4) })
   check('csub', function(x, y) local s = x:csub(y) return s:cmul(s):sum() end, { a, r })
   check('sub', function(x, y) local s = T.sub(x, y) return s:cmul(s):sum() end, { a, torch.randn(3, 4) })
   check('sub number', function(x) local s = x:sub(1.5) return s:cmul(s):sum() end, { a })
   check('neg', function(x) return x:neg():cmul(x):sum() end, { a })
   check('cmul', function(x, y) return x:cmul(y):cmul(x):sum() end, { a, c })
   check('cmul column row', function(x, y) local s = x:cmul(y) return s:cmul(s):sum() end, { c, r })
   check('cdiv', function(x, y) return x:cdiv(y):sum() end, { a, q })
   check('cpow', function(x, y) return x:cpow(y):sum() end, { p, q })
   check('pow', function(x, y) return x:pow(y):sum() end, { p, pos(3, 1) })
   check('cmax', function(x, y) local s = x:cmax(y) return s:cmul(s):sum() end, { a, v })
   check('cmin', function(x, y) local s = x:cmin(y) return s:cmul(s):sum() end, { a, c })
   check('three dimensions', function(x, y) local s = x:cmul(y) + y return s:cmul(s):sum() end, { torch.randn(2, 3, 4), torch.randn(3, 1) })
   check('bias', function(w, bias) local s = w * V(torch.randn(4, 5), false) + bias return s:cmul(s):sum() end, { a, torch.randn(3, 1) })
end

----------------------------------------------------------------------
-- Negative dimension numbers
----------------------------------------------------------------------

function tests.negativeDimensions()
   local t = torch.randn(2, 3, 4)
   local x = V(t)
   tester:eq(x:sum(-1).data, t:sum(3), 'sum', 1e-12)
   tester:eq(x:mean(-2).data, t:mean(2), 'mean', 1e-12)
   tester:eq(x:max(-1).data, (t:max(3)), 'max', 1e-12)
   tester:eq(x:min(-3).data, (t:min(1)), 'min', 1e-12)
   tester:eq(x:select(-1, 2).data, t:select(3, 2), 'select', 1e-12)
   tester:eq(x:select(-1, -1).data, t:select(3, 4), 'select with a negative index', 1e-12)
   tester:eq(x:select(1, -2).data, t:select(1, 1), 'negative index only', 1e-12)
   tester:eq(x:narrow(-2, 2, 2).data, t:narrow(2, 2, 2), 'narrow', 1e-12)
   tester:eq(x:transpose(-1, -2).data, t:transpose(3, 2), 'transpose', 1e-12)
   tester:eq(x:index(-1, torch.LongTensor{ 4, 1 }).data, t:index(3, torch.LongTensor{ 4, 1 }), 'index', 1e-12)
   local gi = torch.LongTensor(2, 3, 1):fill(2)
   tester:eq(x:gather(-1, gi).data, t:gather(3, gi), 'gather', 1e-12)
   tester:eq(T.cat({ x, x }, -1):size():totable(), { 2, 3, 8 }, 'cat of a table')
   tester:eq(T.cat({ x, x }, -3):size():totable(), { 4, 3, 4 }, 'cat of a table, first dimension')
   tester:eq(T.cat(x, x, -2):size():totable(), { 2, 6, 4 }, 'cat of two')
   tester:eq(x:size(-1), 4, 'size')
   tester:eq(x:size(-3), 2, 'size of the first dimension')
   tester:eq(V(torch.randn(2, 1, 1)):squeeze(-1):size():totable(), { 2, 1 }, 'squeeze')

   local w = torch.randn(2, 3, 4)
   check('sum', function(a) local s = a:sum(-1) return s:cmul(s):sum() end, { w })
   check('mean', function(a) local s = a:mean(-2) return s:cmul(s):sum() end, { w })
   check('max', function(a) local s = a:max(-1) return s:cmul(s):sum() end, { w })
   check('select', function(a) local s = a:select(-1, -1) return s:cmul(s):sum() end, { w })
   check('narrow', function(a) local s = a:narrow(-1, 2, 2) return s:cmul(s):sum() end, { w })
   check('transpose', function(a) return a:transpose(-1, -3):cmul(V(torch.randn(4, 3, 2), false)):sum() end, { w })
   check('index', function(a) local s = a:index(-2, torch.LongTensor{ 3, 3, 1 }) return s:cmul(s):sum() end, { w })
   check('gather', function(a) local s = a:gather(-1, gi) return s:cmul(s):sum() end, { w })
   check('cat table', function(a, b) return T.cat({ a, b }, -1):cmul(V(torch.randn(2, 3, 6), false)):sum() end, { w, torch.randn(2, 3, 2) })
   check('cat two', function(a, b) return T.cat(a, b, -2):cmul(V(torch.randn(2, 5, 4), false)):sum() end, { w, torch.randn(2, 2, 4) })
end

----------------------------------------------------------------------
-- x[k] = v
----------------------------------------------------------------------

function tests.assignment()
   -- a result built from pieces
   check('pieces', function(a, b)
      local out = T.zeros(2, 3)
      out[1] = a
      out[2] = b:cmul(b)
      return out:cmul(out):sum()
   end, { torch.randn(3), torch.randn(3) })
   -- a value that is used, then changed, then used again
   check('used before and after', function(a)
      local h = a:mul(2)
      local y = h:exp()
      h[2] = 5
      local z = h:cmul(h)
      h[{ { 1, 2 } }] = y[{ { 3, 4 } }]
      return (y:cmul(z) + h):sum()
   end, { torch.randn(4) })
   check('element of a matrix', function(a, s)
      local h = a:clone()
      h[{ 2, 3 }] = s:sum()
      return h:cmul(h):sum()
   end, { torch.randn(3, 4), torch.randn(2) })
   check('a range gets a tensor', function(a, b)
      local h = a + 0
      h[{ {}, { 2, 3 } }] = b
      return h:cmul(h):cmul(V(torch.randn(3, 4), false)):sum()
   end, { torch.randn(3, 4), torch.randn(3, 2) })
   local mask = torch.ByteTensor{ { 1, 0, 0, 1 }, { 0, 0, 1, 0 }, { 1, 1, 0, 0 } }
   check('a mask gets a number', function(a)
      local h = a:exp()
      h[mask] = 0
      return h:cmul(h):sum()
   end, { torch.randn(3, 4) })
   check('a mask gets a tensor', function(a, b)
      local h = a:exp()
      h[mask] = b
      return h:cmul(h):sum()
   end, { torch.randn(3, 4), torch.randn(5) })
   check('a constant gets a tracked row twice', function(a)
      local out = ad.variable(torch.ones(3, 2))
      out[1] = a
      local first = out:sum()
      out[1] = a:cmul(a)
      return first * out:cmul(out):sum()
   end, { torch.randn(2) })

   -- the tensor that was there before is not changed
   local x = V(torch.Tensor{ 1, 2, 3 })
   local h = x:mul(1)
   local before = h.data
   h[1] = 9
   tester:eq(before, torch.Tensor{ 1, 2, 3 }, 'the earlier tensor is kept')
   tester:eq(h.data, torch.Tensor{ 9, 2, 3 }, 'the Variable has the new value')
   tester:assert(h.requiresGrad and not h:isLeaf(), 'it is a recorded result')
   h:sum():backward()
   tester:eq(x.grad, torch.Tensor{ 0, 1, 1 }, 'no gradient for the element that was replaced')

   -- a leaf that requires a gradient
   tester:assertErrorPattern(function() x[1] = 5 end, 'leaf Variable', 'assignment to a tracked leaf')
   tester:eq(x.data, torch.Tensor{ 1, 2, 3 }, 'the leaf is unchanged')
   -- inside noGrad and on plain Variables the tensor itself is changed
   local p = ad.variable(torch.zeros(3))
   local pd = p.data
   p[2] = 7
   tester:assert(p.data == pd and pd[2] == 7 and not p.requiresGrad, 'assignment to a plain Variable')
   ad.noGrad(function() x[3] = ad.variable(9) end)
   tester:eq(x.data, torch.Tensor{ 1, 2, 9 }, 'assignment inside noGrad')
   -- a plain Variable that gets a tracked value becomes a recorded result
   p[1] = x[1]
   tester:assert(p.requiresGrad and p.data ~= pd, 'a plain Variable that gets a tracked value')
   tester:eq(pd, torch.Tensor{ 0, 7, 0 }, 'its earlier tensor is kept')
end

function tests.inPlaceMessages()
   local x = V(torch.randn(3))
   for _, name in ipairs{ 'zero', 'fill', 'copy', 'resize', 'uniform' } do
      tester:assertErrorPattern(function() return x[name](x, 1) end, 'in place', name .. ' on a tracked Variable')
   end
   local h = x:mul(2)
   tester:assertErrorPattern(function() h:zero() end, 'in place', 'zero on a result')
   tester:assertErrorPattern(function() x:cumprod() end, 'no gradient rule', 'a function without a rule')
end

----------------------------------------------------------------------
-- installGlobal
----------------------------------------------------------------------

function tests.installGlobal()
   local originalSum, originalCat, originalType = torch.sum, torch.cat, torch.type
   tester:assert(not ad.isGlobalInstalled(), 'not installed at the start')
   local x = V(torch.randn(3, 4))
   tester:assertError(function() return torch.sum(x) end, 'torch.sum on a Variable before')
   ad.installGlobal()
   local ok, msg = pcall(function()
      tester:assert(ad.isGlobalInstalled(), 'installed')
      ad.installGlobal()   -- a second call changes nothing
      tester:assert(torch.sum ~= originalSum, 'torch.sum is replaced')
      tester:assert(torch.type == originalType, 'torch.type is not replaced')
      -- plain tensors as before
      local t = torch.randn(3, 4)
      tester:eq(torch.sum(t), originalSum(t), 'sum of a tensor', 1e-12)
      tester:eq(type(torch.sum(t)), 'number', 'sum of a tensor is a number')
      tester:eq(torch.cat({ t, t }, 1):size(1), 6, 'cat of tensors')
      tester:assert(torch.isTensor(torch.cmul(t, t)), 'cmul of tensors gives a tensor')
      tester:eq(torch.zeros(2, 2), t.new(2, 2):zero(), 'zeros')
      tester:eq(x:detach():cumprod(1).data, torch.cumprod(x.data, 1), 'cumprod', 1e-12)
      -- Variables
      local s = torch.sum(x)
      tester:assert(ad.isVariable(s) and s.requiresGrad, 'torch.sum of a Variable')
      tester:assert(ad.isVariable(torch.cat({ x, t }, 1)), 'torch.cat of a table with a Variable')
      tester:assert(ad.isVariable(torch.cat(t, x, 1)), 'torch.cat of a tensor and a Variable')
      tester:assert(ad.isVariable(torch.cumprod(x:detach(), 1)), 'a function without a rule')
      tester:assertErrorPattern(function() return torch.cumprod(x, 1) end, 'no gradient rule', 'the same on a tracked Variable')
      check('global functions', function(a, b)
         local h = torch.tanh(torch.cmul(a, b))
         return torch.sum(torch.cat({ h, torch.exp(a) }, 2)) + torch.mean(torch.pow(b, 2))
      end, { torch.randn(3, 4), torch.randn(3, 4) })
      check('methods and operators while installed', function(a, b)
         local h = (a * b:t()):sigmoid() + a:sum(2)
         return h:cmul(h):mean()
      end, { torch.randn(3, 4), torch.randn(3, 4) })
   end)
   ad.uninstallGlobal()
   tester:assert(ok, 'no error while installed: ' .. tostring(msg))
   tester:assert(not ad.isGlobalInstalled(), 'uninstalled')
   tester:assert(torch.sum == originalSum and torch.cat == originalCat, 'the original functions are back')
   tester:assertError(function() return torch.sum(x) end, 'torch.sum on a Variable after')
   -- methods first used while it was installed still work afterwards
   tester:eq(x:detach():cumprod(1).data, torch.cumprod(x.data, 1), 'a method first used while installed', 1e-12)
end

----------------------------------------------------------------------
-- Rules written for autodiff (not from autograd)
----------------------------------------------------------------------

function tests.rulesMasked()
   local t = torch.randn(3, 4)
   local mask = torch.ByteTensor{ { 1, 0, 0, 1 }, { 0, 0, 1, 0 }, { 1, 1, 0, 0 } }
   local x = V(t)
   local y = x:maskedFill(mask, -5)
   tester:eq(t, x.data, 'maskedFill does not change its argument')
   local expected = t:clone()
   expected[mask] = -5
   tester:eq(y.data, expected, 'maskedFill value')
   tester:eq(x:detach():maskedFill(mask, -5).data, expected, 'also on a Variable without gradient')
   tester:eq(ad.variable(t):maskedFill(ad.variable(mask), -5).data, expected, 'the mask as a Variable')
   check('maskedFill', function(a) local s = a:maskedFill(mask, 2) return s:cmul(s):cmul(a):sum() end, { t })
   check('maskedFill with -inf', function(a)
      local s = a:maskedFill(mask, -math.huge):exp()
      return s:cmul(s):sum()
   end, { t })
   -- the mask is broadcast: a causal mask against a batch of score matrices
   local causal = torch.triu(torch.ones(4, 4), 1):byte()
   local scores = torch.randn(2, 3, 4, 4)
   local filled = V(scores):maskedFill(causal, 0)
   tester:eq(filled:size():totable(), { 2, 3, 4, 4 }, 'broadcast mask: size')
   tester:eq(filled.data[2][3], torch.tril(scores[2][3]), 'broadcast mask: value', 1e-12)
   check('maskedFill broadcast mask', function(a) local s = a:maskedFill(causal, 0.5) return s:cmul(s):sum() end, { scores })
   check('maskedFill broadcast input', function(a)
      local s = a:maskedFill(mask, 0.5)
      return s:cmul(s):cmul(V(torch.randn(3, 4), false)):sum()
   end, { torch.randn(1, 4) })
   check('maskedFill tracked value', function(a, v) local s = a:maskedFill(mask, v:sum()) return s:cmul(s):sum() end, { t, torch.randn(2) })
   check('maskedSelect', function(a) local s = a:maskedSelect(mask) return s:cmul(s):sum() end, { t })
   check('a mask from the values', function(a) local s = a:maskedFill(a:lt(0), 0) return s:cmul(s):sum() end, { t })
end

function tests.rulesElementwiseNew()
   local x, p = torch.randn(3, 4), pos(3, 4)
   check('erf', function(a) return a:erf():cmul(a):sum() end, { x })
   check('erfc', function(a) return a:erfc():cmul(a):sum() end, { x })
   check('erf of a number', function(a) local s = a:sum() return T.erf(s) * s end, { torch.randn(2) })
   check('expm1', function(a) return a:expm1():cmul(a):sum() end, { x })
   check('rsqrt', function(a) return a:rsqrt():cmul(a):cmul(a):sum() end, { p })
   check('cinv', function(a) return a:cinv():sum() end, { p })
   check('log2', function(a) return a:log2():cmul(a):sum() end, { p })
   check('log10', function(a) return a:log10():cmul(a):sum() end, { p })
   check('lgamma', function(a) return a:lgamma():cmul(a):sum() end, { p })
   -- GELU written with erf
   check('gelu', function(a) return (a:cmul((a / math.sqrt(2)):erf() + 1) / 2):sum() end, { x })
   local r = V(x):trunc()
   tester:assert(ad.isVariable(r) and not r.requiresGrad, 'trunc has no gradient')
end

function tests.rulesProducts()
   local a, b, v = torch.randn(3, 4), torch.randn(4, 2), torch.randn(4)
   check('mm', function(x, y) local s = x:mm(y) return s:cmul(s):sum() end, { a, b })
   check('torch.mm', function(x, y) local s = T.mm(x, y) return s:cmul(s):sum() end, { a, b })
   check('mv', function(x, y) local s = x:mv(y) return s:cmul(s):sum() end, { a, v })
   check('dot', function(x, y) local s = x:dot(y) return s * s end, { v, torch.randn(4) })
   check('dot of matrices', function(x, y) local s = T.dot(x, y) return s * s + s end, { a, torch.randn(3, 4) })
   tester:eq(V(a):mm(V(b)).data, a * b, 'mm value', 1e-12)
   tester:eq(V(v):dot(V(v)):item(), v:dot(v), 'dot value', 1e-12)
end

function tests.rulesPermute()
   local t = torch.randn(2, 3, 4, 5)
   tester:eq(V(t):permute(3, 1, 4, 2).data, t:permute(3, 1, 4, 2), 'permute value')
   tester:eq(V(t):permute(1, 2, -1, -2).data, t:permute(1, 2, 4, 3), 'negative dimensions')
   check('permute', function(a) return a:permute(3, 1, 4, 2):cmul(V(torch.randn(4, 2, 5, 3), false)):sum() end, { t })
   check('permute negative', function(a) return a:permute(-1, 1, 2, -2):cmul(V(torch.randn(5, 2, 3, 4), false)):sum() end, { t })
   check('permute then view', function(a)
      return a:permute(2, 1, 3, 4):contiguous():view(3, 40):cmul(V(torch.randn(3, 40), false)):sum()
   end, { t })
   -- unsqueeze
   local m = torch.randn(3, 4)
   tester:eq(V(m):unsqueeze(1):size():totable(), { 1, 3, 4 }, 'unsqueeze 1')
   tester:eq(V(m):unsqueeze(2):size():totable(), { 3, 1, 4 }, 'unsqueeze 2')
   tester:eq(V(m):unsqueeze(3):size():totable(), { 3, 4, 1 }, 'unsqueeze 3')
   tester:eq(V(m):unsqueeze(-1):size():totable(), { 3, 4, 1 }, 'unsqueeze -1')
   tester:eq(V(m):unsqueeze(-3):size():totable(), { 1, 3, 4 }, 'unsqueeze -3')
   tester:eq(T.unsqueeze(m:t(), 2).data, m:t():contiguous():view(4, 1, 3), 'unsqueeze of a plain, non contiguous tensor')
   tester:assertErrorPattern(function() return V(m):unsqueeze(4) end, 'out of range', 'unsqueeze out of range')
   check('unsqueeze', function(a) return (a:unsqueeze(2) + a:unsqueeze(1)):pow(2):sum() end, { torch.randn(3, 3) })
end

function tests.rulesStatistics()
   local t = torch.randn(3, 5)
   tester:eq(V(t):var():item(), t:var(), 'var value', 1e-12)
   tester:eq(V(t):std(2).data, t:std(2), 'std value', 1e-12)
   check('var', function(a) local s = a:var() return s * s end, { t })
   check('std', function(a) local s = a:std() return s * s + s end, { t })
   check('var dim', function(a) local s = a:var(2) return s:cmul(s):sum() end, { t })
   check('var dim 1', function(a) local s = a:var(1) return s:cmul(s):sum() end, { t })
   check('var dim by n', function(a) local s = a:var(2, true) return s:cmul(s):sum() end, { t })
   check('std dim', function(a) local s = a:std(2) return s:cmul(s):cmul(V(torch.randn(3, 1), false)):sum() end, { t })
   check('std dim by n', function(a) local s = a:std(1, true) return s:cmul(s):sum() end, { t })
   check('std negative dim', function(a) local s = a:std(-1) return s:cmul(s):sum() end, { t })
   -- layer normalisation written out
   check('layer norm', function(a, gamma, beta)
      local mean = a:mean(-1)
      local sd = (a:var(-1, true) + 1e-5):sqrt()
      local n = (a - mean) / sd
      return n:cmul(gamma):add(beta):pow(2):cmul(V(torch.randn(3, 5), false)):sum()
   end, { t, torch.randn(5), torch.randn(5) })

   check('norm', function(a) local s = a:norm() return s * s + s end, { t })
   check('norm 1', function(a) local s = a:norm(1) return s * s end, { t })
   check('norm 3', function(a) local s = a:norm(3) return s * s end, { t })
   check('norm 2 dim', function(a) local s = a:norm(2, 2) return s:cmul(s):cmul(s):sum() end, { t })
   check('norm 1 dim', function(a) local s = a:norm(1, 1) return s:cmul(s):sum() end, { t })
   check('norm 3 dim', function(a) local s = a:norm(3, -1) return s:cmul(s):sum() end, { t })
   tester:eq(V(t):norm(2, 2).data, t:norm(2, 2), 'norm value', 1e-12)

   check('cumsum', function(a) local s = a:cumsum() return s:cmul(s):sum() end, { t })
   check('cumsum dim', function(a) local s = a:cumsum(2) return s:cmul(s):cmul(V(torch.randn(3, 5), false)):sum() end, { t })
   check('cumsum negative dim', function(a) local s = a:cumsum(-1) return s:cmul(s):sum() end, { t })
   check('cumsum of a vector', function(a) local s = a:cumsum() return s:cmul(s):sum() end, { torch.randn(6) })
   tester:eq(V(t):cumsum(2).data, t:cumsum(2), 'cumsum value', 1e-12)
end

function tests.rulesTriangleTakeSort()
   local m = torch.randn(4, 4)
   check('tril', function(a) local s = a:tril() return s:cmul(s):cmul(a):sum() end, { m })
   check('tril k', function(a) local s = a:tril(-1) return s:cmul(s):cmul(a):sum() end, { m })
   check('triu', function(a) local s = a:triu() return s:cmul(s):cmul(a):sum() end, { m })
   check('triu k', function(a) local s = a:triu(1) return s:cmul(s):cmul(a):sum() end, { torch.randn(3, 5) })

   local idx = torch.LongTensor{ { 1, 16, 6 }, { 6, 2, 6 } }
   tester:eq(V(m):take(idx).data, m:take(idx), 'take value')
   check('take with repeated positions', function(a) local s = a:take(idx) return s:cmul(s):cmul(V(torch.randn(2, 3), false)):sum() end, { m })

   local t = torch.randn(3, 6)
   local w = torch.randn(3, 6)
   local sv, si = V(t):sort(2, true)
   local ev, ei = t:sort(2, true)
   tester:eq(sv.data, ev, 'sort values')
   tester:eq(si.data, ei, 'sort indexes')
   tester:assert(sv.requiresGrad and not si.requiresGrad, 'the values have a gradient, the indexes have none')
   check('sort', function(a) local s = a:sort() return s:cmul(V(w, false)):cmul(s):sum() end, { t })
   check('sort descending', function(a) local s = a:sort(2, true) return s:cmul(V(w, false)):cmul(s):sum() end, { t })
   check('sort dim 1', function(a) local s = a:sort(1) return s:cmul(V(w, false)):cmul(s):sum() end, { t })
   check('sort negative dim', function(a) local s = a:sort(-2) return s:cmul(V(w, false)):cmul(s):sum() end, { t })

   local kv, ki = V(t):topk(2, 2, true, true)
   local xv, xi = t:topk(2, 2, true, true)
   tester:eq(kv.data, xv, 'topk values')
   tester:eq(ki.data, xi, 'topk indexes')
   local w2 = torch.randn(3, 2)
   check('topk largest', function(a) local s = a:topk(2, 2, true, true) return s:cmul(V(w2, false)):cmul(s):sum() end, { t })
   check('topk smallest', function(a) local s = a:topk(2) return s:cmul(s):sum() end, { t })
   check('topk negative dim', function(a) local s = a:topk(2, -1, true) return s:cmul(s):sum() end, { t })
   check('topk dim 1', function(a) local s = a:topk(2, 1, true, true) return s:cmul(V(torch.randn(2, 6), false)):cmul(s):sum() end, { t })

   -- sampling: no gradient, but a tracked Variable is accepted
   local probs = V(torch.rand(3, 5):add(0.1))
   local sample = probs:multinomial(2)
   tester:assert(ad.isVariable(sample) and not sample.requiresGrad, 'multinomial gives a Variable without gradient')
   tester:eq(sample:size():totable(), { 3, 2 }, 'multinomial size')
   tester:eq(torch.type(sample.data), 'torch.LongTensor', 'multinomial type')
   -- the indexes can be used to pick values, with gradient
   check('gather with topk indexes', function(a)
      local _, index = a:topk(2, 2, true)
      return a:gather(2, index.data):pow(2):sum()
   end, { t })
end

function tests.splitAndChunk()
   local t = torch.randn(4, 7)
   local pieces = V(t):split(3, 2)
   tester:eq(#pieces, 3, 'number of pieces')
   local plain = t:split(3, 2)
   for i = 1, 3 do
      tester:assert(ad.isVariable(pieces[i]) and pieces[i].requiresGrad, 'piece ' .. i .. ' is a tracked Variable')
      tester:eq(pieces[i].data, plain[i], 'piece ' .. i)
   end
   tester:eq(#V(t):split(2), 2, 'the dimension is 1 if not given')
   tester:eq(V(t):split(3, -1)[3]:size():totable(), { 4, 1 }, 'negative dimension')
   tester:eq(#T.split(t, 3, 2), 3, 'through autodiff.torch, on a plain tensor')
   local chunks = V(t):chunk(3, 2)
   tester:eq(#chunks, 3, 'chunk: number of pieces')
   tester:eq(chunks[1].data, t:chunk(3, 2)[1], 'chunk: first piece')
   check('split', function(a)
      local p = a:split(3, 2)
      return p[1]:cmul(p[2]):sum() + p[3]:pow(3):sum()
   end, { t })
   check('chunk into query, key and value', function(a)
      local q, k, v = table.unpack(a:chunk(3, -1))
      return (q * k:t()):cmul(V(torch.randn(4, 4), false)):sum() + v:pow(2):sum()
   end, { torch.randn(4, 6) })
end

-- One head of attention, as a GPT has it, with the functions added above
function tests.attentionHead()
   local B, Tm, C = 2, 4, 6
   local causal = torch.triu(torch.ones(Tm, Tm), 1):byte()
   check('attention', function(x, wq, wk, wv)
      local q = x:bmm(wq:unsqueeze(1):expand(B, C, C))
      local k = x:bmm(wk:unsqueeze(1):expand(B, C, C))
      local v = x:bmm(wv:unsqueeze(1):expand(B, C, C))
      local att = q:bmm(k:transpose(-1, -2)) / math.sqrt(C)
      att = att:maskedFill(causal, -math.huge)
      -- softmax along the last dimension
      local e = (att - att:max(-1)):exp()
      att = e / e:sum(-1)
      local y = att:bmm(v)
      return y:cmul(V(torch.randn(B, Tm, C), false)):sum()
   end, { torch.randn(B, Tm, C), torch.randn(C, C):mul(0.5), torch.randn(C, C):mul(0.5), torch.randn(C, C):mul(0.5) })
end

-- The numerical check itself: it must reject a rule that is slightly wrong.
function tests.gradcheckDetectsWrongRule()
   local Variable = ad.Variable
   local function square(wrong)
      local rule = { function(g, ans, x) return torch.cmul(g, x):mul(wrong) end }
      return function(a)
         return Variable.apply('square', function(x) return torch.cmul(x, x) end, 'grad', rule, a):sum()
      end
   end
   local x = torch.randn(3, 4)
   local ok = ad.gradcheck(square(2), { x })
   tester:assert(ok, 'the right rule passes')
   local bad, err = ad.gradcheck(square(2.02), { x })
   tester:assert(not bad and err > 1e-5, 'a rule that is 1% wrong fails')
   tester:assertErrorPattern(function() ad.gradcheck(function(a) return a.data:sum() end, { x }) end,
      'did not return a Variable', 'a function that leaves the Variables')
end

----------------------------------------------------------------------
-- Against torch-autograd, when it is installed: the copied rules give the same gradients
----------------------------------------------------------------------

function tests.againstAutograd()
   local ok, autograd = pcall(require, 'autograd')
   if not ok then
      print('autograd is not installed: comparison skipped')
      return
   end
   -- each function is written once, against a table of functions: torch for autograd,
   -- which overloads it while it runs, and autodiff.torch here
   local fns = {
      function(t, p) return t.sum(t.cmul(t.tanh(p.x), t.exp(p.y))) end,
      function(t, p) return t.sum(t.cdiv(t.sin(p.x), t.add(t.cmul(p.y, p.y), 1))) end,
      function(t, p) return t.sum(t.cmul(t.sum(p.x, 2), t.mean(p.y, 2))) end,
      function(t, p) return t.sum(t.pow(t.sigmoid(p.x), 3)) + t.mean(t.sqrt(t.add(t.abs(p.y), 1))) end,
      function(t, p) return t.sum(t.cmul(t.view(p.x, 2, 6), t.view(t.narrow(t.cat(p.y, p.x, 1), 1, 2, 3), 2, 6))) end,
      function(t, p) return t.sum(t.cmul(t.expand(t.narrow(p.x, 2, 1, 1), 3, 4), p.y)) end,
      function(t, p) return t.max(t.cmul(p.x, p.y)) + t.min(p.x) end,
      function(t, p) return t.sum(t.clamp(t.cmul(p.x, p.y), -0.3, 0.3)) end,
      function(t, p) return t.sum(t.log1p(t.pow(t.cmax(p.x, p.y), 2))) end,
   }
   for i, f in ipairs(fns) do
      local xt, yt = torch.randn(3, 4), torch.randn(3, 4)
      local g = autograd(function(p) return f(torch, p) end, { optimize = false })({ x = xt, y = yt })
      local x, y = V(xt:clone()), V(yt:clone())
      local out = f(T, { x = x, y = y })
      out:backward()
      tester:eq(x.grad, g.x, 'function ' .. i .. ': gradient of x', 1e-10)
      tester:eq(y.grad, g.y, 'function ' .. i .. ': gradient of y', 1e-10)
   end
end

tester:add(tests)
tester:run(_G.__autodiff_tests)
_G.__autodiff_tests = nil

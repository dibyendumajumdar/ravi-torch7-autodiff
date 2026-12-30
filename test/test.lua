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
   tester:assertErrorPattern(function() x:zero() end, 'no gradient rule', 'zero on a tracked Variable')
   tester:assertErrorPattern(function() x:fill(1) end, 'no gradient rule', 'fill on a tracked Variable')
   tester:assertErrorPattern(function() x:cumsum() end, 'no gradient rule', 'a function without a rule')
   tester:assertErrorPattern(function() return T.cumsum(x) end, 'no gradient rule', 'the same through autodiff.torch')
   tester:eq(x.data, before, 'the data is unchanged after the errors')
   -- allowed without recording, and on a Variable that needs no gradient
   ad.noGrad(function() x:fill(2) end)
   tester:eq(x.data, torch.Tensor{ 2, 2, 2 }, 'fill inside noGrad')
   local p = ad.variable(torch.zeros(3))
   p:fill(4)
   tester:eq(p.data, torch.Tensor{ 4, 4, 4 }, 'fill on a plain Variable')
   tester:eq(p:cumsum().data, torch.Tensor{ 4, 8, 12 }, 'a function without a rule on a plain Variable')
   tester:eq(x:detach():cumsum().data, torch.Tensor{ 2, 4, 6 }, 'and on a detached one')

   -- x[k] = v
   tester:assertErrorPattern(function() x[1] = 5 end, 'not supported', 'assignment to a tracked Variable')
   tester:assertErrorPattern(function() p[1] = x[1] end, 'not supported', 'assignment of a tracked value')
   p[2] = 7
   tester:eq(p.data, torch.Tensor{ 4, 7, 4 }, 'assignment to a plain Variable')
   ad.noGrad(function() x[3] = ad.variable(9) end)
   tester:eq(x.data, torch.Tensor{ 2, 2, 9 }, 'assignment inside noGrad')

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

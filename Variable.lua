--[[
Variable: a tensor (or a number) that remembers how it was computed.

Fields:
  data          the torch tensor, or a Lua number
  requiresGrad  true if gradients are to be computed for it
  grad          the gradient, set by backward() on leaves that require one
  gradFn        how it was computed, for results of operations: nil for a leaf

Operations on Variables are found in three ways:
  * operators and x[k], through the metatable;
  * methods, x:sum(), through __index;
  * free functions, in the table autodiff.torch.
The global torch table is not changed.
]]
local rules = require 'autodiff.rules'

local isTensor = torch.isTensor

local Variable = {}
local methods = {}        -- methods of a Variable, by name; filled on demand
local state = {
   recording = true,      -- false inside autodiff.noGrad
   seq = 0,               -- counter: gives each recorded result its place in the order
}
Variable.state = state

-- the functions of the torch table that autodiff.installGlobal has replaced, by name
local originals = {}
Variable.originals = originals

-- functions that change their tensor and have no out-of-place meaning
local inPlace = {}
for _, name in ipairs{ 'zero', 'fill', 'copy', 'resize', 'resizeAs', 'set', 'apply', 'map', 'map2',
                       'indexFill', 'indexCopy', 'indexAdd', 'maskedCopy', 'scatter', 'scatterAdd',
                       'uniform', 'normal', 'bernoulli', 'random', 'cauchy', 'logNormal', 'exponential', 'geometric' } do
   inPlace[name] = true
end
Variable.methods = methods

-- placed in gradFn when the graph has been freed by backward()
local FREED = { freed = true }
Variable.FREED = FREED

local function isVariable(v)
   return getmetatable(v) == Variable
end
Variable.isVariable = isVariable

local function new(data, requiresGrad)
   return setmetatable({ data = data, requiresGrad = requiresGrad or false }, Variable)
end

-- Makes a leaf Variable from a tensor or a number.
function Variable.new(data, opt)
   if isVariable(data) then
      data = data.data
   end
   if not isTensor(data) and type(data) ~= 'number' then
      error('autodiff.variable: a tensor or a number is expected, got ' .. torch.type(data))
   end
   local requiresGrad = false
   if type(opt) == 'table' then
      requiresGrad = opt.requiresGrad and true or false
   elseif opt ~= nil then
      requiresGrad = opt and true or false
   end
   return new(data, requiresGrad)
end

local function unwrap(v)
   if isVariable(v) then
      return v.data
   end
   return v
end
Variable.unwrap = unwrap

--[[ Applies fn to the arguments and wraps the result.

kind is
  'grad'    fn has the gradient rule `rule`; the result is always a Variable
  'nograd'  the result never has a gradient
  'query'   the result is returned as it is
  'other'   no rule: an error if an argument requires a gradient while recording
]]
local function apply(name, fn, kind, rule, ...)
   local n = select('#', ...)
   local args = { ... }
   local values = {}
   local tracked = false
   for i = 1, n do
      local v = args[i]
      if isVariable(v) then
         values[i] = v.data
         tracked = tracked or v.requiresGrad
      elseif type(v) == 'table' and not isTensor(v) and getmetatable(v) == nil then
         -- a list that may hold Variables, as in cat{a, b}
         local list
         for j = 1, #v do
            if isVariable(v[j]) then
               list = list or {}
               tracked = tracked or v[j].requiresGrad
            end
         end
         if list then
            for j = 1, #v do list[j] = unwrap(v[j]) end
            values[i] = list
         else
            values[i] = v
         end
      else
         values[i] = v
      end
   end

   if rule and rule ~= true and rule.prepare then
      rule.prepare(values, n)
   end

   if kind == 'query' then
      return fn(table.unpack(values, 1, n))
   end

   tracked = tracked and state.recording
   if tracked and kind == 'other' then
      if inPlace[name] then
         error("autodiff: '" .. name .. "' changes its tensor in place, which is not possible for a Variable " ..
               "that requires a gradient. Call it inside autodiff.noGrad (for example to initialise or " ..
               "update a parameter), or on x.data.", 3)
      end
      error("autodiff: '" .. name .. "' has no gradient rule and was called with a Variable that requires " ..
            "a gradient. If no gradient is wanted, call it inside autodiff.noGrad or on x:detach().", 3)
   end

   local results = table.pack(fn(table.unpack(values, 1, n)))
   for i = 1, results.n do
      local r = results[i]
      if isTensor(r) or (kind == 'grad' and i == 1 and type(r) == 'number') then
         results[i] = new(r, false)
      end
   end
   if tracked and kind == 'grad' then
      local out = results[1]
      state.seq = state.seq + 1
      out.requiresGrad = true
      out.gradFn = { name = name, rule = rule, args = args, values = values, n = n, seq = state.seq }
   end
   return table.unpack(results, 1, results.n)
end
Variable.apply = apply

-- The plain function behind a name: torch[name], or the tensor method of that name.
local function plainFunction(name)
   local fn = originals[name] or torch[name]
   if type(fn) == 'function' then
      return fn
   end
   return function(x, ...)
      local m = (isTensor(x) or type(x) == 'table') and x[name]
      if type(m) ~= 'function' then
         error("autodiff: '" .. name .. "' is not a function of " .. torch.type(x), 3)
      end
      return m(x, ...)
   end
end

local function kindOf(name)
   if rules.grad[name] then
      return 'grad', rules.grad[name]
   elseif rules.nograd[name] then
      return 'nograd', rules.nograd[name]
   elseif rules.query[name] then
      return 'query', rules.query[name]
   end
   return 'other'
end

-- Functions that are written with other functions on Variables, by name
local composites = {}
Variable.composites = composites

-- A function that accepts Variables, for the torch function `name`.
-- With a rule it has the out-of-place meaning: torch.add(x, y), not x:add(y).
local function wrapTorch(name)
   if Variable.composites[name] then
      return Variable.composites[name]
   end
   local kind, rule = kindOf(name)
   local fn
   if kind == 'other' then
      -- no rule: as the tensor method, which may change the tensor in place
      fn = function(x, ...)
         if isTensor(x) and type(x[name]) == 'function' then
            return x[name](x, ...)
         end
         local f = originals[name] or torch[name]
         if type(f) ~= 'function' then
            error("autodiff: there is no torch function '" .. name .. "'", 3)
         end
         return f(x, ...)
      end
   else
      fn = (type(rule) == 'table' and rule.fn) or plainFunction(name)
   end
   return function(...)
      return apply(name, fn, kind, rule, ...)
   end
end
Variable.wrapTorch = wrapTorch

----------------------------------------------------------------------
-- Methods that are not Torch functions
----------------------------------------------------------------------

-- The value of a Variable that holds one number.
function methods:item()
   local d = self.data
   if type(d) == 'number' then
      return d
   end
   if d:nElement() ~= 1 then
      error('autodiff: item() needs a Variable with one element, this one has ' .. d:nElement(), 2)
   end
   return d:view(1)[1]
end

-- A Variable with the same data and no history.
function methods:detach()
   return new(self.data, false)
end

-- Sets the gradient to zero.
function methods:zeroGrad()
   local g = rawget(self, 'grad')
   if isTensor(g) then
      g:zero()
   elseif g ~= nil then
      rawset(self, 'grad', 0)
   end
   return self
end

function methods:isLeaf()
   return rawget(self, 'gradFn') == nil
end

function methods:backward(gradOutput, opt)
   return require('autodiff.engine').backward(self, gradOutput, opt)
end

-- split(x, size [, dim]): a list of pieces of the given size along the dimension (1 if not
-- given); the last piece may be smaller. Each piece is made with narrow.
function composites.split(x, size, dim)
   if not isVariable(x) then
      x = new(x, false)
   end
   local nd = x.data:dim()
   dim = dim or 1
   if dim < 0 then dim = nd + 1 + dim end
   local total = x.data:size(dim)
   local pieces = {}
   local start = 1
   while start <= total do
      local len = math.min(size, total - start + 1)
      pieces[#pieces + 1] = x:narrow(dim, start, len)
      start = start + len
   end
   return pieces
end

-- chunk(x, n [, dim]): a list of n pieces of equal size (the last may be smaller)
function composites.chunk(x, n, dim)
   local data = unwrap(x)
   local d = dim or 1
   if d < 0 then d = data:dim() + 1 + d end
   return composites.split(x, math.ceil(data:size(d) / n), dim)
end

----------------------------------------------------------------------
-- Metatable
----------------------------------------------------------------------

function Variable.__index(self, k)
   if type(k) == 'string' then
      local m = methods[k]
      if m == nil then
         local data = rawget(self, 'data')
         if composites[k] or rules.grad[k] or type(torch[k]) == 'function' or
            (isTensor(data) and type(data[k]) == 'function') then
            m = wrapTorch(k)
            methods[k] = m
         end
      end
      return m
   end
   return apply('index []', rules.get.fn, 'grad', rules.get, self, k)
end

function Variable.__newindex(self, k, v)
   if type(k) == 'string' then
      rawset(self, k, v)
      return
   end
   if state.recording and (self.requiresGrad or (isVariable(v) and v.requiresGrad)) then
      --[[ The assignment is recorded: self becomes the result of the function set(old, k, v),
      where `old` takes over the previous value and history of self. Results computed from
      self before the assignment still name self as their argument; the engine finds the
      value they used through gradFn.replaced. ]]
      if rawget(self, 'gradFn') == nil and self.requiresGrad then
         error('autodiff: x[k] = v on a leaf Variable that requires a gradient. Its value would no longer ' ..
               'be the one the gradient is computed for. Change it inside autodiff.noGrad, or assign ' ..
               'into a copy: local y = x:clone(); y[k] = v', 2)
      end
      if not isTensor(self.data) then
         error('autodiff: x[k] = v needs a Variable that holds a tensor', 2)
      end
      local old = new(self.data, self.requiresGrad)
      rawset(old, 'gradFn', rawget(self, 'gradFn'))
      local out = apply('assignment []', rules.set.fn, 'grad', rules.set, old, k, v)
      rawset(self, 'data', out.data)
      rawset(self, 'requiresGrad', true)
      local gf = rawget(out, 'gradFn')
      gf.replaced = old
      rawset(self, 'gradFn', gf)
      return
   end
   self.data[unwrap(k)] = unwrap(v)
end

local function operator(name)
   local rule = rules.operators[name]
   local opname = 'operator ' .. name
   return function(a, b)
      return apply(opname, rule.fn, 'grad', rule, a, b)
   end
end

Variable.__add = operator('add')
Variable.__sub = operator('sub')
Variable.__mul = operator('mul')
Variable.__div = operator('div')
Variable.__pow = operator('pow')
do
   local rule = rules.operators.unm
   Variable.__unm = function(a)
      return apply('operator unm', rule.fn, 'grad', rule, a)
   end
end

-- Comparisons of Variables that hold numbers give a boolean
function Variable.__lt(a, b) return unwrap(a) < unwrap(b) end
function Variable.__le(a, b) return unwrap(a) <= unwrap(b) end

function Variable.__len(self)
   return #self.data
end

function Variable.__tostring(self)
   local d = self.data
   local head = 'autodiff.Variable'
   if self.requiresGrad then
      local gf = rawget(self, 'gradFn')
      head = head .. (gf and gf ~= FREED and ' (requiresGrad, from ' .. gf.name .. ')' or ' (requiresGrad)')
   end
   if type(d) == 'number' then
      return head .. ': ' .. tostring(d)
   end
   return tostring(d) .. '[' .. head .. ']\n'
end

return Variable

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

   if kind == 'query' then
      return fn(table.unpack(values, 1, n))
   end

   tracked = tracked and state.recording
   if tracked and kind == 'other' then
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
   local fn = torch[name]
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
      return 'nograd'
   elseif rules.query[name] then
      return 'query'
   end
   return 'other'
end

-- A function that accepts Variables, for the torch function `name`.
-- With a rule it has the out-of-place meaning: torch.add(x, y), not x:add(y).
local function wrapTorch(name)
   local kind, rule = kindOf(name)
   local fn
   if kind == 'other' then
      -- no rule: as the tensor method, which may change the tensor in place
      fn = function(x, ...)
         if isTensor(x) and type(x[name]) == 'function' then
            return x[name](x, ...)
         end
         local f = torch[name]
         if type(f) ~= 'function' then
            error("autodiff: there is no torch function '" .. name .. "'", 3)
         end
         return f(x, ...)
      end
   else
      fn = (rule and rule.fn) or plainFunction(name)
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

----------------------------------------------------------------------
-- Metatable
----------------------------------------------------------------------

function Variable.__index(self, k)
   if type(k) == 'string' then
      local m = methods[k]
      if m == nil then
         local data = rawget(self, 'data')
         if type(torch[k]) == 'function' or (isTensor(data) and type(data[k]) == 'function') then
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
      error('autodiff: x[k] = v is not supported for a Variable that requires a gradient. ' ..
            'Change x.data inside autodiff.noGrad, or build the result with cat, narrow and maskedFill.', 2)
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

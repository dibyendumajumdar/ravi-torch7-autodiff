--[[
autodiff.nn: modules in the shape of PyTorch's torch.nn.

   local ad = require 'autodiff'
   local nn = ad.nn

   local Net, parent = ad.class('Net', nn.Module)
   function Net:__init(nIn, nHidden, nOut)
      parent.__init(self)
      self.hidden = nn.Linear(nIn, nHidden)
      self.out = nn.Linear(nHidden, nOut)
   end
   function Net:forward(x)
      return self.out(self.hidden(x):tanh())
   end

   local net = Net(4, 8, 2)
   local y = net(x)                  -- the same as net:forward(x)
   local params = net:parameters()   -- a list of Variables

A field of a module that is a Variable requiring a gradient is a parameter; a field that
is a module is a child. Nothing has to be registered. Fields are visited in the order of
their names, numbers first, so the order of the parameters is always the same.

(These are not the modules of the Torch7 package `nn`, which have updateOutput and
updateGradInput. nn.wrap, at the end of this file, makes one of those usable here.)
]]
local Variable = require 'autodiff.Variable'
local F = require 'autodiff.functional'

local isVariable = Variable.isVariable
local isTensor = torch.isTensor

local nn = {}

----------------------------------------------------------------------
-- Classes
----------------------------------------------------------------------

-- the metamethods a class takes over from its parent (Lua does not look these up
-- through __index)
local inherited = { '__call', '__tostring', '__len' }

--[[ class(name [, parent]) returns a new class and its parent. An object is made by
calling the class, which calls its __init:

   local Point, parent = ad.class('Point')
   function Point:__init(x) self.x = x end
   local p = Point(3)
]]
local function class(name, parent)
   local cls = {}
   cls.__index = cls
   cls.__name = name
   if parent then
      for _, m in ipairs(inherited) do
         cls[m] = rawget(parent, m)
      end
   end
   setmetatable(cls, {
      __index = parent,
      __call = function(c, ...)
         local object = setmetatable({}, c)
         object:__init(...)
         return object
      end,
   })
   return cls, parent
end
nn.class = class

----------------------------------------------------------------------
-- Module
----------------------------------------------------------------------

local Module = class('Module')
nn.Module = Module
Module.__isModule = true

local function isModule(v)
   return type(v) == 'table' and not isVariable(v) and not isTensor(v) and v.__isModule == true
end
nn.isModule = isModule

function Module:__init()
   self.training = true
end

-- model(x) is model:forward(x)
function Module.__call(self, ...)
   return self:forward(...)
end

function Module:forward()
   error("autodiff: the module '" .. tostring(self.__name) .. "' has no forward function", 2)
end

-- the names of the fields, numbers first, then strings, each in order
local function sortedKeys(t)
   local numbers, strings = {}, {}
   for k in pairs(t) do
      if type(k) == 'number' then
         numbers[#numbers + 1] = k
      elseif type(k) == 'string' then
         strings[#strings + 1] = k
      end
   end
   table.sort(numbers)
   table.sort(strings)
   for _, k in ipairs(strings) do
      numbers[#numbers + 1] = k
   end
   return numbers
end

-- calls fn(name, variable, module) for every Variable in the fields of the module and of
-- its children, with the path of field names joined by dots
local function walk(module, prefix, fn, seenModules)
   if seenModules[module] then
      return
   end
   seenModules[module] = true
   for _, k in ipairs(sortedKeys(module)) do
      local v = rawget(module, k)
      if isVariable(v) then
         fn(prefix .. tostring(k), v, module, k)
      elseif isModule(v) then
         walk(v, prefix .. tostring(k) .. '.', fn, seenModules)
      end
   end
end

--[[ The parameters: a table from name to Variable, and the list of names in order. The
name is the path of field names, as 'hidden.weight'. A Variable that is reached twice
(tied weights) is listed once, under the first name. ]]
function Module:namedParameters()
   local byName, names, seen = {}, {}, {}
   walk(self, '', function(name, v)
      if v.requiresGrad and not seen[v] then
         seen[v] = true
         byName[name] = v
         names[#names + 1] = name
      end
   end, {})
   return byName, names
end

-- The parameters as a list of Variables.
function Module:parameters()
   local byName, names = self:namedParameters()
   local list = {}
   for i, name in ipairs(names) do
      list[i] = byName[name]
   end
   return list
end

-- The number of elements in all parameters.
function Module:numParameters()
   local n = 0
   for _, p in ipairs(self:parameters()) do
      n = n + (isTensor(p.data) and p.data:nElement() or 1)
   end
   return n
end

-- The modules directly below this one, in order.
function Module:children()
   local list = {}
   for _, k in ipairs(sortedKeys(self)) do
      local v = rawget(self, k)
      if isModule(v) then
         list[#list + 1] = v
      end
   end
   return list
end

-- This module and all below it, each once.
function Module:modules()
   local list, seen = {}, {}
   local function visit(m)
      if not seen[m] then
         seen[m] = true
         list[#list + 1] = m
         for _, c in ipairs(m:children()) do visit(c) end
      end
   end
   visit(self)
   return list
end

-- Calls fn(module) for this module and all below it.
function Module:apply(fn)
   for _, m in ipairs(self:modules()) do
      fn(m)
   end
   return self
end

-- Training mode (dropout is active), for this module and all below it.
function Module:train(mode)
   if mode == nil then mode = true end
   for _, m in ipairs(self:modules()) do
      m.training = mode
      if m.onTrain then m:onTrain(mode) end
   end
   return self
end

-- Evaluation mode.
function Module:eval()
   return self:train(false)
end

-- Sets the gradients of all parameters to zero.
function Module:zeroGrad()
   for _, p in ipairs(self:parameters()) do
      p:zeroGrad()
   end
   return self
end

--[[ Converts every Variable in the fields of the modules (parameters and others, such as
a mask) to the given tensor type, for example 'torch.FloatTensor'. ]]
function Module:type(typeName)
   if typeName == nil then
      local p = self:parameters()[1]
      return p and torch.type(p.data) or nil
   end
   local seen = {}
   walk(self, '', function(_, v)
      if not seen[v] then
         seen[v] = true
         if isTensor(v.data) then
            v.data = v.data:type(typeName)
         end
         local g = rawget(v, 'grad')
         if isTensor(g) then
            rawset(v, 'grad', g:type(typeName))
         end
      end
   end, {})
   for _, m in ipairs(self:modules()) do
      if m.onType then m:onType(typeName) end
   end
   return self
end

function Module:float() return self:type('torch.FloatTensor') end
function Module:double() return self:type('torch.DoubleTensor') end
function Module:cuda() return self:type('torch.CudaTensor') end

--[[ The parameters as a table from name to tensor. The tensors are those of the model,
not copies. To save a model: torch.save(file, model:stateDict()). ]]
function Module:stateDict()
   local byName = self:namedParameters()
   local state = {}
   for name, p in pairs(byName) do
      state[name] = p.data
   end
   return state
end

--[[ Copies the tensors of a table made by stateDict into the parameters. The names and
sizes must agree; with strict = false, names that are missing on either side are left
alone. ]]
function Module:loadStateDict(state, strict)
   if strict == nil then strict = true end
   local byName, names = self:namedParameters()
   local problems = {}
   for _, name in ipairs(names) do
      local t = state[name]
      local p = byName[name]
      if t == nil then
         if strict then problems[#problems + 1] = 'missing: ' .. name end
      elseif not isTensor(t) or t:nElement() ~= p.data:nElement() then
         problems[#problems + 1] = 'wrong size: ' .. name
      end
   end
   if strict then
      local extra = {}
      for name in pairs(state) do
         if byName[name] == nil then extra[#extra + 1] = 'not in the model: ' .. tostring(name) end
      end
      table.sort(extra)
      for _, e in ipairs(extra) do problems[#problems + 1] = e end
   end
   if #problems > 0 then
      error('autodiff: loadStateDict: ' .. table.concat(problems, '; '), 2)
   end
   for _, name in ipairs(names) do
      local t = state[name]
      if t ~= nil then
         byName[name].data:copy(t)
      end
   end
   return self
end

function Module:__tostring()
   local lines = {}
   local function describe(m, indent, label)
      local head = indent .. (label and (label .. ': ') or '') .. tostring(m.__name)
      if m.describe then
         head = head .. '(' .. m:describe() .. ')'
      end
      lines[#lines + 1] = head
      for _, k in ipairs(sortedKeys(m)) do
         local v = rawget(m, k)
         if isModule(v) then
            describe(v, indent .. '  ', tostring(k))
         end
      end
   end
   describe(self, '', nil)
   return table.concat(lines, '\n')
end

----------------------------------------------------------------------
-- Layers
----------------------------------------------------------------------

local function parameter(tensor)
   return Variable.new(tensor, true)
end
-- A Variable that requires a gradient: a parameter when stored in a field of a module.
nn.parameter = parameter

--[[ Linear(nIn, nOut [, {bias = false}]): y = x * weight^T + bias. weight has size
nOut x nIn. The input has nIn in its last dimension. ]]
local Linear, parent = class('Linear', Module)
nn.Linear = Linear

function Linear:__init(nIn, nOut, opt)
   parent.__init(self)
   self.nIn, self.nOut = nIn, nOut
   local bound = 1 / math.sqrt(nIn)
   self.weight = parameter(torch.Tensor(nOut, nIn):uniform(-bound, bound))
   if not (opt and opt.bias == false) then
      self.bias = parameter(torch.Tensor(nOut):uniform(-bound, bound))
   end
end

function Linear:forward(x)
   return F.linear(x, self.weight, self.bias)
end

function Linear:describe()
   return self.nIn .. ' -> ' .. self.nOut .. (self.bias and '' or ', no bias')
end

--[[ Embedding(n, size): a table of n rows; forward(indexes) returns the rows with the
given numbers (from 1). ]]
local Embedding = class('Embedding', Module)
nn.Embedding = Embedding

function Embedding:__init(n, size)
   Module.__init(self)
   self.n, self.size = n, size
   self.weight = parameter(torch.Tensor(n, size):normal(0, 1))
end

function Embedding:forward(indexes)
   return F.embedding(self.weight, indexes)
end

function Embedding:describe()
   return self.n .. ' x ' .. self.size
end

--[[ LayerNorm(size [, {eps = 1e-5, bias = false}]): normalises along the last dimension,
which has the given size. ]]
local LayerNorm = class('LayerNorm', Module)
nn.LayerNorm = LayerNorm

function LayerNorm:__init(size, opt)
   Module.__init(self)
   self.size = size
   self.eps = opt and opt.eps or 1e-5
   self.weight = parameter(torch.ones(size))
   if not (opt and opt.bias == false) then
      self.bias = parameter(torch.zeros(size))
   end
end

function LayerNorm:forward(x)
   return F.layerNorm(x, self.weight, self.bias, self.eps)
end

function LayerNorm:describe()
   return tostring(self.size)
end

-- Dropout(p): active in training mode only.
local Dropout = class('Dropout', Module)
nn.Dropout = Dropout

function Dropout:__init(p)
   Module.__init(self)
   self.p = p or 0.5
end

function Dropout:forward(x)
   return F.dropout(x, self.p, self.training)
end

function Dropout:describe()
   return tostring(self.p)
end

-- Activations as modules
local function activation(name, fn)
   local A = class(name, Module)
   function A:forward(x)
      return fn(x)
   end
   nn[name] = A
end
activation('ReLU', F.relu)
activation('Tanh', F.tanh)
activation('Sigmoid', F.sigmoid)

-- GELU([approximate]): GELU('tanh') is the tanh approximation
local GELU = class('GELU', Module)
nn.GELU = GELU

function GELU:__init(approximate)
   Module.__init(self)
   self.approximate = approximate
end

function GELU:forward(x)
   return F.gelu(x, self.approximate)
end

--[[ ModuleList(m1, m2, ...) or ModuleList{m1, m2, ...}: a list of modules. list[i] is the
i-th, #list their number, list:add(m) appends. It has no forward. ]]
local ModuleList = class('ModuleList', Module)
nn.ModuleList = ModuleList

function ModuleList:__init(...)
   Module.__init(self)
   local list = { ... }
   if #list == 1 and not isModule(list[1]) and type(list[1]) == 'table' then
      list = list[1]
   end
   for _, m in ipairs(list) do
      self:add(m)
   end
end

function ModuleList:add(m)
   if not isModule(m) then
      error('autodiff: a module is expected, got ' .. torch.type(m), 2)
   end
   rawset(self, #self + 1, m)
   return self
end

-- Sequential(m1, m2, ...): forward passes the input through the modules in order.
local Sequential = class('Sequential', ModuleList)
nn.Sequential = Sequential

function Sequential:forward(x)
   for i = 1, #self do
      x = self[i](x)
   end
   return x
end

----------------------------------------------------------------------
-- Gradient clipping
----------------------------------------------------------------------

--[[ clipGradNorm(parameters, maxNorm): if the norm of all gradients together is above
maxNorm, they are scaled so that it is maxNorm. Returns the norm before scaling. ]]
function nn.clipGradNorm(parameters, maxNorm)
   local total = 0
   for _, p in ipairs(parameters) do
      local g = rawget(p, 'grad')
      if isTensor(g) then
         local n = g:norm()
         total = total + n * n
      elseif g then
         total = total + g * g
      end
   end
   total = math.sqrt(total)
   if total > maxNorm then
      local scale = maxNorm / (total + 1e-6)
      for _, p in ipairs(parameters) do
         local g = rawget(p, 'grad')
         if isTensor(g) then
            g:mul(scale)
         elseif g then
            rawset(p, 'grad', g * scale)
         end
      end
   end
   return total
end

----------------------------------------------------------------------
-- Modules of the Torch7 package nn
----------------------------------------------------------------------

--[[ wrap(m): a module of the Torch7 package `nn` (nn.SpatialConvolution, a whole
nn.Sequential ...) as a module here. Its forward takes one tensor (a Variable or a plain
tensor) and gives one tensor.

The weights of m are its parameters here: the Variables share the tensors of m, so an
optimizer that changes them changes m.

To the engine the wrapped module is one operation. Its gradient comes from m:backward,
which uses what m remembers from its last forward. If the module was called again
between the forward and the backward of a result (the same module used twice in one
computation), its forward is run once more with the old input first. That gives a wrong
gradient for modules that draw random numbers in forward, such as nn.Dropout: use
autodiff's own Dropout around the wrapped module instead. ]]
local Wrapped = class('Wrapped', Module)
nn.Wrapped = Wrapped

function Wrapped:__init(m)
   Module.__init(self)
   if type(m) ~= 'table' or type(m.updateOutput) ~= 'function' then
      error('autodiff: wrap needs a module of the nn package', 3)
   end
   self.module = m          -- not a module in the sense of this file: it is not walked
   self.calls = 0
   local weights, gradWeights = m:parameters()
   self.gradWeights = gradWeights or {}
   self.count = weights and #weights or 0
   -- the parameters, in the order of m:parameters(); also stored in fields so that they
   -- are found as parameters of this module
   local list = {}
   for i = 1, self.count do
      local name = 'p' .. i
      if rawequal(weights[i], m.weight) then
         name = 'weight'
      elseif rawequal(weights[i], m.bias) then
         name = 'bias'
      end
      list[i] = parameter(weights[i])
      self[name] = list[i]
   end
   self.wrappedParameters = list
end

function Wrapped:describe()
   return torch.type(self.module)
end

function Wrapped:onTrain(mode)
   if mode then self.module:training() else self.module:evaluate() end
end

function Wrapped:onType(typeName)
   self.module:type(typeName)
   -- type() of nn may have made new tensors: share them again
   local weights, gradWeights = self.module:parameters()
   self.gradWeights = gradWeights or {}
   for i, p in ipairs(self.wrappedParameters) do
      p.data = weights[i]
      rawset(p, 'grad', nil)
   end
end

function Wrapped:forward(x)
   local m = self.module
   local wrapped = self
   self.calls = self.calls + 1
   local call = self.calls
   local count = self.count
   local done            -- the gradient this call was last worked out for

   local gradInput, gradParams
   local function backward(g, input)
      if done ~= g then
         if wrapped.calls ~= call then
            m:forward(input)
            wrapped.calls = wrapped.calls + 1
            call = wrapped.calls
         end
         m:zeroGradParameters()
         local gi = m:backward(input, g)
         gradInput = isTensor(gi) and gi:clone() or nil
         gradParams = {}
         for i = 1, count do
            gradParams[i] = wrapped.gradWeights[i]:clone()
         end
         done = g
      end
   end

   local rule = {
      function(g, ans, input)
         backward(g, input)
         return gradInput
      end,
   }
   for i = 1, count do
      rule[i + 1] = function(g, ans, input)
         backward(g, input)
         return gradParams[i]
      end
   end

   local function fn(input)
      if not isTensor(input) then
         error('autodiff: a wrapped nn module takes one tensor', 0)
      end
      return m:forward(input):clone()
   end
   return Variable.apply(torch.type(m), fn, 'grad', rule, x, table.unpack(self.wrappedParameters))
end

function nn.wrap(m)
   return Wrapped(m)
end

return nn

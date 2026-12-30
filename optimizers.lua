--[[
autodiff.optim: optimizers in the shape of PyTorch's torch.optim.

   local optimizer = ad.optim.AdamW(model:parameters(), {lr = 3e-4, weightDecay = 0.1})
   ...
   optimizer:zeroGrad()
   loss:backward()
   optimizer:step()

The first argument is a list of Variables, or a list of groups, each a table with a field
`params` (a list of Variables) and options that hold for that group only:

   ad.optim.AdamW({ {params = decay, weightDecay = 0.1}, {params = noDecay, weightDecay = 0} }, {lr = 3e-4})

step() changes the tensors of the parameters in place, from their gradients. A parameter
without a gradient is left alone. The options are fields of the group (optimizer.groups[i]);
optimizer:setLr(lr) sets the learning rate of all groups.
]]
local Variable = require 'autodiff.Variable'
local nn = require 'autodiff.modules'

local isVariable = Variable.isVariable
local isTensor = torch.isTensor

local optim = {}

local Optimizer = nn.class('Optimizer')
optim.Optimizer = Optimizer

function Optimizer:__init(params, opt, defaults)
   if type(params) ~= 'table' or isVariable(params) or params[1] == nil then
      error('autodiff: an optimizer needs a list of parameters (model:parameters())', 3)
   end
   opt = opt or {}
   for k in pairs(opt) do
      if defaults[k] == nil then
         error("autodiff: unknown option '" .. tostring(k) .. "' for " .. self.__name, 3)
      end
   end
   local groups = {}
   if isVariable(params[1]) then
      groups[1] = { params = params }
   else
      for i, g in ipairs(params) do
         if type(g) ~= 'table' or type(g.params) ~= 'table' then
            error('autodiff: group ' .. i .. ' of the parameters has no field params', 3)
         end
         local group = {}
         for k, v in pairs(g) do
            if k ~= 'params' and defaults[k] == nil then
               error("autodiff: unknown option '" .. tostring(k) .. "' in group " .. i, 3)
            end
            group[k] = v
         end
         groups[i] = group
      end
   end
   local seen = {}
   for i, group in ipairs(groups) do
      for k, v in pairs(defaults) do
         if group[k] == nil then
            if opt[k] ~= nil then group[k] = opt[k] else group[k] = v end
         end
      end
      for j, p in ipairs(group.params) do
         if not isVariable(p) then
            error('autodiff: parameter ' .. j .. ' of group ' .. i .. ' is not a Variable', 3)
         end
         if seen[p] then
            error('autodiff: a parameter is in more than one group', 3)
         end
         seen[p] = true
      end
   end
   self.groups = groups
   self.state = setmetatable({}, { __mode = 'k' })   -- by parameter
   self.steps = 0
end

-- Sets the gradients of all parameters to zero.
function Optimizer:zeroGrad()
   for _, group in ipairs(self.groups) do
      for _, p in ipairs(group.params) do
         p:zeroGrad()
      end
   end
end

-- Sets the learning rate of all groups.
function Optimizer:setLr(lr)
   for _, group in ipairs(self.groups) do
      group.lr = lr
   end
end

-- One update of all parameters.
function Optimizer:step()
   self.steps = self.steps + 1
   for _, group in ipairs(self.groups) do
      for _, p in ipairs(group.params) do
         local g = rawget(p, 'grad')
         if g ~= nil then
            if not isTensor(p.data) then
               error('autodiff: an optimizer needs parameters that hold tensors', 2)
            end
            local state = self.state[p]
            if state == nil then
               state = { t = 0 }
               self.state[p] = state
            end
            state.t = state.t + 1
            self:update(p.data, g, group, state)
         end
      end
   end
end

----------------------------------------------------------------------
-- SGD: {lr = 0.01, momentum = 0, dampening = 0, weightDecay = 0, nesterov = false}
----------------------------------------------------------------------
local SGD = nn.class('SGD', Optimizer)
optim.SGD = SGD

function SGD:__init(params, opt)
   Optimizer.__init(self, params, opt,
      { lr = 0.01, momentum = 0, dampening = 0, weightDecay = 0, nesterov = false })
   for _, group in ipairs(self.groups) do
      if group.nesterov and (group.momentum <= 0 or group.dampening ~= 0) then
         error('autodiff: nesterov needs a momentum and no dampening', 2)
      end
   end
end

function SGD:update(x, g, o, state)
   if o.weightDecay ~= 0 then
      g = torch.add(g, o.weightDecay, x)
   end
   if o.momentum ~= 0 then
      if state.buffer == nil then
         state.buffer = g:clone()
      else
         state.buffer:mul(o.momentum):add(1 - o.dampening, g)
      end
      if o.nesterov then
         g = torch.add(g, o.momentum, state.buffer)
      else
         g = state.buffer
      end
   end
   x:add(-o.lr, g)
end

----------------------------------------------------------------------
-- Adam: {lr = 0.001, betas = {0.9, 0.999}, eps = 1e-8, weightDecay = 0}
-- The weight decay is added to the gradient (L2 penalty).
-- AdamW: the same with weightDecay = 0.01, applied to the weights directly ("decoupled").
----------------------------------------------------------------------
local Adam = nn.class('Adam', Optimizer)
optim.Adam = Adam

function Adam:__init(params, opt, weightDecay)
   Optimizer.__init(self, params, opt,
      { lr = 0.001, betas = { 0.9, 0.999 }, eps = 1e-8, weightDecay = weightDecay or 0 })
end

function Adam:update(x, g, o, state)
   local beta1, beta2 = o.betas[1], o.betas[2]
   if o.weightDecay ~= 0 then
      if self.decoupled then
         x:mul(1 - o.lr * o.weightDecay)
      else
         g = torch.add(g, o.weightDecay, x)
      end
   end
   if state.m == nil then
      state.m = g.new(g:size()):zero()
      state.v = g.new(g:size()):zero()
      state.denominator = g.new(g:size())
   end
   state.m:mul(beta1):add(1 - beta1, g)
   state.v:mul(beta2):addcmul(1 - beta2, g, g)
   local t = state.t
   local denominator = state.denominator
   denominator:copy(state.v):sqrt():div(math.sqrt(1 - beta2 ^ t)):add(o.eps)
   x:addcdiv(-o.lr / (1 - beta1 ^ t), state.m, denominator)
end

local AdamW = nn.class('AdamW', Adam)
optim.AdamW = AdamW
AdamW.decoupled = true

function AdamW:__init(params, opt)
   Adam.__init(self, params, opt, 0.01)
end

return optim

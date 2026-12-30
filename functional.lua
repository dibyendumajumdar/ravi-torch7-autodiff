--[[
autodiff.functional: functions of a network that keep no state. They are written with the
operations on Variables, so they need no gradient rules of their own.

   local F = require('autodiff').functional
   local loss = F.crossEntropy(logits, targets)

Arguments may be Variables or plain tensors. Dimensions count from 1; a negative number
counts from the end, and where a dimension can be left out it is the last one.
]]
local Variable = require 'autodiff.Variable'

local isVariable = Variable.isVariable
local isTensor = torch.isTensor

local F = {}

local function var(x)
   if isVariable(x) then
      return x
   end
   return Variable.new(x, false)
end

local function plain(x)
   if isVariable(x) then
      return x.data
   end
   return x
end

local function lastDim(x, dim)
   local nd = x.data:dim()
   dim = dim or nd
   if dim < 0 then dim = nd + 1 + dim end
   return dim
end

----------------------------------------------------------------------
-- Activations
----------------------------------------------------------------------

function F.relu(x)
   return var(x):cmax(0)
end

function F.tanh(x)
   return var(x):tanh()
end

function F.sigmoid(x)
   return var(x):sigmoid()
end

local sqrt2 = math.sqrt(2)
local sqrt2OverPi = math.sqrt(2 / math.pi)

-- GELU: x * Phi(x), with the normal distribution function Phi written with erf.
-- F.gelu(x, 'tanh') is the approximation 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))).
function F.gelu(x, approximate)
   x = var(x)
   if approximate == 'tanh' then
      local inner = (x + x:pow(3) * 0.044715) * sqrt2OverPi
      return x:cmul(inner:tanh() + 1) * 0.5
   end
   return x:cmul((x / sqrt2):erf() + 1) * 0.5
end

-- The largest value along a dimension is taken off before exp, so that exp cannot
-- overflow. It is a constant for the gradient: the result does not depend on it.
local function shifted(x, dim)
   local m = torch.max(x.data, dim)
   return x - m
end

function F.softmax(x, dim)
   x = var(x)
   dim = lastDim(x, dim)
   local e = shifted(x, dim):exp()
   return e / e:sum(dim)
end

function F.logSoftmax(x, dim)
   x = var(x)
   dim = lastDim(x, dim)
   local s = shifted(x, dim)
   return s - s:exp():sum(dim):log()
end

----------------------------------------------------------------------
-- Losses. opt.reduction is 'mean' (the default), 'sum' or 'none'.
----------------------------------------------------------------------

local function reduce(v, opt)
   local reduction = opt and opt.reduction or 'mean'
   if reduction == 'mean' then
      return v:mean()
   elseif reduction == 'sum' then
      return v:sum()
   elseif reduction == 'none' then
      return v
   end
   error("autodiff: reduction must be 'mean', 'sum' or 'none'", 3)
end

function F.mseLoss(input, target, opt)
   local d = var(input) - target
   return reduce(d:cmul(d), opt)
end

--[[ nllLoss(logProbabilities, targets): the negative log probability of the target class.
logProbabilities has the classes in its last dimension; targets holds class numbers from 1
(a LongTensor, or any tensor or Variable with whole numbers) with the size of the other
dimensions. ]]
function F.nllLoss(logp, targets, opt)
   logp = var(logp)
   local t = plain(targets)
   if not isTensor(t) then
      t = torch.LongTensor{ t }
   end
   t = t:long()
   local nClasses = logp.data:size(logp.data:dim())
   if logp.data:nElement() / nClasses ~= t:nElement() then
      error('autodiff: nllLoss: ' .. t:nElement() .. ' targets for ' ..
            logp.data:nElement() / nClasses .. ' rows of probabilities', 2)
   end
   if t:min() < 1 or t:max() > nClasses then
      error('autodiff: nllLoss: the targets must be class numbers from 1 to ' .. nClasses, 2)
   end
   local flat = logp
   if logp.data:dim() ~= 2 then
      flat = logp:contiguous():view(-1, nClasses)
   end
   local picked = flat:gather(2, t:contiguous():view(-1, 1)):neg()
   local reduction = opt and opt.reduction or 'mean'
   if reduction == 'none' then
      return picked:view(t:size())
   end
   return reduce(picked, opt)
end

-- crossEntropy(logits, targets): logSoftmax along the last dimension, then nllLoss.
function F.crossEntropy(logits, targets, opt)
   return F.nllLoss(F.logSoftmax(logits, -1), targets, opt)
end

----------------------------------------------------------------------
-- Layers as functions
----------------------------------------------------------------------

--[[ linear(x, weight [, bias]): x * weight^T + bias. weight has size nOut x nIn, as in
PyTorch; x has nIn in its last dimension and any number of dimensions before it. ]]
function F.linear(x, weight, bias)
   x = var(x)
   weight = var(weight)
   local nd = x.data:dim()
   local out
   if nd == 1 then
      out = weight:mv(x)
   elseif nd == 2 then
      out = x:mm(weight:t())
   else
      local size = x.data:size():totable()
      local nIn = size[nd]
      size[nd] = weight.data:size(1)
      out = x:contiguous():view(-1, nIn):mm(weight:t())
      if bias then
         out = out + bias
      end
      return out:view(table.unpack(size))
   end
   if bias then
      out = out + bias
   end
   return out
end

--[[ embedding(weight, indexes): the rows of weight with the given numbers (from 1). The
result has the size of indexes with the row size of weight added as the last dimension. ]]
function F.embedding(weight, indexes)
   weight = var(weight)
   local idx = plain(indexes)
   if not isTensor(idx) then
      idx = torch.LongTensor{ idx }
   end
   idx = idx:long()
   local size = idx:size():totable()
   size[#size + 1] = weight.data:size(2)
   local rows = weight:index(1, idx:contiguous():view(-1))
   return rows:view(table.unpack(size))
end

--[[ layerNorm(x, weight, bias, eps), the last three optional: x is brought to mean 0 and variance 1 along
its last dimension, then multiplied by weight and bias is added. eps (1e-5) is added to
the variance. ]]
function F.layerNorm(x, weight, bias, eps)
   x = var(x)
   local mean = x:mean(-1)
   local centred = x - mean
   local variance = centred:cmul(centred):mean(-1)
   local out = centred / (variance + (eps or 1e-5)):sqrt()
   if weight then
      out = out:cmul(weight)
   end
   if bias then
      out = out + bias
   end
   return out
end

--[[ dropout(x, p, training): while training each element is set to 0 with probability p
and the others are divided by 1 - p. Otherwise x is returned. training is true if it is
not given. ]]
function F.dropout(x, p, training)
   x = var(x)
   p = p or 0.5
   if training == false or p == 0 then
      return x
   end
   if p < 0 or p >= 1 then
      error('autodiff: dropout: the probability must be at least 0 and below 1', 2)
   end
   local mask = x.data.new(x.data:size()):bernoulli(1 - p):div(1 - p)
   return x:cmul(mask)
end

return F

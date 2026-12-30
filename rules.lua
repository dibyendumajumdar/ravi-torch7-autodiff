--[[
The gradient rules.

For a function f(x, y, ...) with result ans, the rule is a list with one function for each
argument: rule[i](g, ans, x, y, ...) returns the gradient with respect to argument i, given
the gradient g with respect to ans. A rule function returns nil where there is no gradient.
All arguments are plain tensors and numbers; the rules call Torch directly.

Most of this file is derived from torch-autograd (src/gradfuns.lua),
Copyright 2015 Twitter, Inc., licensed under the Apache License, Version 2.0.
Changes:
 * the rules are kept in plain tables by function name; autograd registered them
   through its overload mechanism;
 * references to autograd's code generation and tape (Value, DirectNode, getValue) are removed;
 * expand, expandAs and the element-wise rules use util.sumToSize, which also handles
   dimensions added in front;
 * gather uses scatterAdd, so an index that is given several times gets all its gradients;
 * view-like rules make the gradient contiguous before viewing it;
 * the rules for functions that change their argument in place (copy, scatter) are dropped:
   autodiff does not differentiate in-place changes;
 * double, float, cpow, csub, sub and neg are added;
 * the element-wise functions and operators broadcast their arguments (util.broadcast);
 * add takes the form add(x, number, y);
 * the rule for x[k] = v (set) copies the tensor, where autograd changed it in place;
 * a rule may have a `prepare` function that normalises the arguments before the call:
   it is used to accept negative dimension numbers.
]]
local util = require 'autodiff.util'

local isTensor = torch.isTensor
local unbroadcast = util.unbroadcast
local elemwiseMul = util.elemwiseMul
local elemwiseDiv = util.elemwiseDiv
local pow = util.elemwisePow
local broadcast = util.broadcast

local function none() return nil end

-- Returns a function that spreads the gradient of a reduction (sum, mean, max ...) over the
-- shape of x, and the number of elements that were reduced to one.
local function repeatToMatchShape(x, axis)
   if not isTensor(x) then
      return function(g) return g end, 1
   end
   if not axis then
      return function(g)
         return util.fill(x, isTensor(g) and torch.sum(g) or g)
      end, x:nElement()
   else
      local size = x:size():fill(1)
      size[axis] = x:size(axis)
      return function(g) return torch.repeatTensor(g, size) end, size[axis]
   end
end

local rules = {}

----------------------------------------------------------------------
-- Operators. The functions are applied to plain values: tensors and numbers.
----------------------------------------------------------------------
rules.operators = {}

rules.operators.add = {
   fn = function(a, b)
      a, b = broadcast(a, b)
      return a + b
   end,
   function(g, ans, x, y) return unbroadcast(g, ans, x) end,
   function(g, ans, x, y) return unbroadcast(g, ans, y) end,
}
rules.operators.sub = {
   fn = function(a, b)
      a, b = broadcast(a, b)
      return a - b
   end,
   function(g, ans, x, y) return unbroadcast(g, ans, x) end,
   function(g, ans, x, y) return unbroadcast(-g, ans, y) end,
}
-- As in Torch7, * between two tensors is the matrix product (or the dot product of two
-- vectors); with a number it multiplies every element.
rules.operators.mul = {
   fn = function(a, b) return a * b end,
   function(g, ans, A, B)
      local isTensorA = isTensor(A)
      local isTensorB = isTensor(B)
      if not isTensorA and isTensorB then
         return torch.sum(elemwiseMul(g, B))
      elseif isTensorB and B:dim() == 2 then
         return g * B:t()
      elseif isTensorA and A:dim() == 2 then
         if not isTensorB then
            return elemwiseMul(g, B)
         else
            return torch.ger(g, B)
         end
      else
         return B * g
      end
   end,
   function(g, ans, A, B)
      local isTensorA = isTensor(A)
      local isTensorB = isTensor(B)
      if not isTensorB and isTensorA then
         return torch.sum(elemwiseMul(g, A))
      elseif isTensorA and A:dim() == 2 then
         return A:t() * g
      elseif isTensorB and B:dim() == 2 then
         if not isTensorA then
            return elemwiseMul(g, A)
         else
            return torch.ger(A, g)
         end
      else
         return A * g
      end
   end,
}
rules.operators.div = {
   fn = util.elemwiseDiv,
   function(g, ans, x, y) return unbroadcast(elemwiseDiv(g, y), ans, x) end,
   function(g, ans, x, y) return unbroadcast(elemwiseMul(-g, elemwiseDiv(x, pow(y, 2))), ans, y) end,
}
rules.operators.pow = {
   fn = util.elemwisePow,
   function(g, ans, x, y)
      return unbroadcast(elemwiseMul(elemwiseMul(g, y), pow(x, y - 1)), ans, x)
   end,
   function(g, ans, x, y)
      return unbroadcast(elemwiseMul(g, elemwiseMul(isTensor(x) and torch.log(x) or math.log(x), ans)), ans, y)
   end,
}
rules.operators.unm = {
   fn = function(a) return -a end,
   function(g, ans, x) return -g end,
}

-- x[k]
rules.get = {
   fn = function(x, k) return x[k] end,
   function(g, ans, x, k)
      local out = util.zerosLike(x)
      out[k] = g
      return out
   end,
   none,
}

-- x[k] = v, as a function that returns a changed copy of x
rules.set = {
   fn = function(x, k, v)
      local out = x:clone()
      out[k] = v
      return out
   end,
   function(g, ans, x, k, v)
      local out = g:clone()
      out[k] = 0
      return out
   end,
   none,
   function(g, ans, x, k, v)
      local gk = g[k]
      if isTensor(v) then
         return gk:clone():viewAs(v)
      elseif isTensor(gk) then
         return torch.sum(gk)
      else
         return gk
      end
   end,
}

----------------------------------------------------------------------
-- Negative dimension numbers: -1 is the last dimension of the first argument.
----------------------------------------------------------------------
local function dimAt(...)
   local positions = { ... }
   return function(values)
      local x = values[1]
      if isTensor(x) then
         for _, p in ipairs(positions) do
            local d = values[p]
            if type(d) == 'number' and d < 0 then
               values[p] = x:dim() + 1 + d
            end
         end
      end
   end
end
local dim2 = dimAt(2)

----------------------------------------------------------------------
-- Functions with a gradient, by name. The function called is torch[name], or the
-- tensor method of that name where the torch table has none.
----------------------------------------------------------------------
local grad = {}
rules.grad = grad

-- add(x, y) and add(x, number, y), which is x + number * y
grad.add = {
   fn = function(x, a, b)
      if b == nil then
         x, a = broadcast(x, a)
         return x + a
      end
      x, b = broadcast(x, b)
      return torch.add(x, a, b)
   end,
   function(g, ans, x, a, b) return unbroadcast(g, ans, x) end,
   function(g, ans, x, a, b)
      if b == nil then
         return unbroadcast(g, ans, a)
      end
      return torch.sum(elemwiseMul(g, b))
   end,
   function(g, ans, x, a, b) return unbroadcast(g * a, ans, b) end,
}
grad.csub = {
   fn = rules.operators.sub.fn,
   rules.operators.sub[1],
   rules.operators.sub[2],
}
grad.sub = grad.csub
grad.neg = {
   function(g, ans, x) return -g end,
}
grad.cmul = {
   fn = elemwiseMul,
   function(g, ans, x, y) return unbroadcast(elemwiseMul(y, g), ans, x) end,
   function(g, ans, x, y) return unbroadcast(elemwiseMul(x, g), ans, y) end,
}
grad.mul = {
   function(g, ans, x, y) return unbroadcast(elemwiseMul(y, g), ans, x) end,
   function(g, ans, x, y) return unbroadcast(elemwiseMul(x, g), ans, y) end,
}
grad.div = {
   function(g, ans, x, y) return unbroadcast(elemwiseDiv(g, y), ans, x) end,
   function(g, ans, x, y) return unbroadcast(elemwiseMul(-g, elemwiseDiv(x, pow(y, 2))), ans, y) end,
}
grad.cdiv = {
   fn = elemwiseDiv,
   function(g, ans, x, y) return unbroadcast(elemwiseDiv(g, y), ans, x) end,
   function(g, ans, x, y) return unbroadcast(elemwiseMul(-g, elemwiseDiv(x, pow(y, 2))), ans, y) end,
}
-- pow also takes two tensors here: Torch has cpow for that
grad.pow = { fn = util.elemwisePow, rules.operators.pow[1], rules.operators.pow[2] }
grad.cpow = grad.pow
grad.ger = {
   -- only vectors
   function(g, ans, x, y) return g * y end,
   function(g, ans, x, y) return g:t() * x end,
}
grad.inverse = {
   function(g, ans, x) return -((ans:t() * g) * ans:t()) end,
}
grad.exp = {
   function(g, ans, x) return elemwiseMul(ans, g) end,
}
grad.tanh = {
   function(g, ans, x) return elemwiseMul(g, 1 - elemwiseMul(ans, ans)) end,
}
grad.sinh = {
   function(g, ans, x) return elemwiseMul(g, torch.cosh(x)) end,
}
grad.cosh = {
   function(g, ans, x) return elemwiseMul(g, torch.sinh(x)) end,
}
grad.abs = {
   function(g, ans, x)
      if isTensor(x) then
         return elemwiseMul(g, torch.sign(x))
      else
         return g * (x > 0 and 1 or x < 0 and -1 or 0)
      end
   end,
}
grad.clamp = {
   function(g, ans, x, minVal, maxVal)
      local mask = torch.eq(torch.ne(ans, minVal), torch.ne(ans, maxVal)):typeAs(g)
      return elemwiseMul(g, mask)
   end,
   none, none,
}
grad.contiguous = {
   function(g, ans, x) return g end,
}
grad.clone = {
   function(g, ans, x) return g end,
}
-- cat(x, y [, dim]) or cat({x1, x2, ...} [, dim])
grad.cat = {
   prepare = function(values)
      local x, y, dim = values[1], values[2], values[3]
      if isTensor(x) then
         if type(dim) == 'number' and dim < 0 then values[3] = x:dim() + 1 + dim end
      elseif type(y) == 'number' and y < 0 and isTensor(x[1]) then
         values[2] = x[1]:dim() + 1 + y
      end
   end,
   function(g, ans, x, y, dim)
      if isTensor(x) then
         dim = dim or x:dim()
         return g:narrow(dim, 1, x:size(dim))
      else
         -- a table of tensors: the second argument is the dimension
         return util.catTableGradient(g, x, y)
      end
   end,
   function(g, ans, x, y, dim)
      if isTensor(y) then
         dim = dim or x:dim()
         return g:narrow(dim, x:size(dim) + 1, y:size(dim))
      else
         return nil
      end
   end,
   none,
}
grad.view = {
   function(g, ans, x) return g:contiguous():view(x:size()) end,
}
grad.viewAs = {
   function(g, ans, x, template) return g:contiguous():view(x:size()) end,
   none,
}
grad.reshape = {
   function(g, ans, x) return g:contiguous():view(x:size()) end,
}
grad.expand = {
   function(g, ans, x) return util.sumToSize(g, x:size():totable()) end,
}
grad.expandAs = {
   function(g, ans, x, template) return util.sumToSize(g, x:size():totable()) end,
   none,
}
grad.select = {
   prepare = function(values)
      dim2(values)
      local x, i = values[1], values[3]
      if isTensor(x) and type(i) == 'number' and i < 0 then
         values[3] = x:size(values[2]) + 1 + i
      end
   end,
   function(g, ans, x, dim, index) return util.selectSliceCopy(g, x, dim, index) end,
   none, none,
}
grad.index = {
   prepare = dim2,
   function(g, ans, x, dim, index) return util.indexAdd(g, x, dim, index) end,
   none, none,
}
grad.narrow = {
   prepare = dim2,
   function(g, ans, x, dim, index, size) return util.narrowSliceCopy(g, x, dim, index, size) end,
   none, none, none,
}
grad.sum = {
   prepare = dim2,
   function(g, ans, x, axis)
      local repeater = repeatToMatchShape(x, axis)
      return repeater(g)
   end,
   none,
}
grad.mean = {
   prepare = dim2,
   function(g, ans, x, axis)
      local repeater, nrepeats = repeatToMatchShape(x, axis)
      return repeater(g) / nrepeats
   end,
   none,
}
grad.sqrt = {
   function(g, ans, x) return elemwiseMul(elemwiseMul(g, 0.5), torch.pow(x, -0.5)) end,
}
grad.sin = {
   function(g, ans, x) return elemwiseMul(g, torch.cos(x)) end,
}
grad.cos = {
   function(g, ans, x) return elemwiseMul(g, -torch.sin(x)) end,
}
grad.tan = {
   function(g, ans, x) return elemwiseDiv(g, torch.pow(torch.cos(x), 2.0)) end,
}
grad.log = {
   function(g, ans, x) return elemwiseDiv(g, x) end,
}
grad.log1p = {
   function(g, ans, x) return elemwiseDiv(g, x + 1) end,
}
-- min and max: over all elements, or along a dimension (then the second result, the
-- indexes, has no gradient). Equal elements all receive the gradient.
grad.min = {
   prepare = dim2,
   function(g, ans, x, axis)
      local repeater = repeatToMatchShape(x, axis)
      return util.setNotEqual(x, repeater(ans), repeater(g))
   end,
   none,
}
grad.max = grad.min
local function pairRule(name)
   return {
      fn = function(a, b)
         a, b = broadcast(a, b)
         return torch[name](a, b)
      end,
      function(g, ans, x, y) return unbroadcast(util.setNotEqual(x, ans, g), ans, x) end,
      function(g, ans, x, y) return unbroadcast(util.setNotEqual(y, ans, g), ans, y) end,
   }
end
grad.cmin = pairRule('cmin')
grad.cmax = pairRule('cmax')
grad.transpose = {
   prepare = dimAt(2, 3),
   function(g, ans, x, d1, d2) return g:transpose(d1, d2) end,
   none, none,
}
grad.t = {
   function(g, ans, x) return g:t() end,
}
grad.long = {
   function(g, ans, x) return g:typeAs(x) end,
}
grad.double = grad.long
grad.float = grad.long
grad.typeAs = {
   function(g, ans, x, y) return g:typeAs(x) end,
   none,
}
grad.repeatTensor = {
   function(g, ans, x)
      local Dg = g:dim()
      local Dx = x:dim()
      -- Sum matching blocks without concatenating along a new dimension.
      -- Keep singleton dimensions so subsequent axis indices stay valid.
      for i = Dx, 1, -1 do
         local blocks = torch.split(g, x:size(i), Dg - Dx + i)
         g = blocks[1]
         for j = 2, #blocks do
            g = torch.add(g, blocks[j])
         end
      end
      for i = 1, Dg - Dx do
         g = torch.sum(g, i)
      end
      return g:contiguous():view(x:size())
   end,
}
grad.squeeze = {
   prepare = dim2,
   function(g, ans, x) return g:contiguous():view(x:size()) end,
   none,
}
grad.sigmoid = {
   function(g, ans, x) return elemwiseMul(g, elemwiseMul(1 - ans, ans)) end,
}
grad.gather = {
   prepare = dim2,
   function(g, ans, x, dim, index) return util.zerosLike(x):scatterAdd(dim, index, g) end,
   none, none,
}
grad.bmm = {
   function(g, ans, x, y) return torch.bmm(g, y:transpose(3, 2)) end,
   function(g, ans, x, y) return torch.bmm(x:transpose(3, 2), g) end,
}
-- baddbmm has three patterns: (M, X, Y), (v1, M, X, Y) and (v1, M, v2, X, Y)
grad.baddbmm = {
   function(g, ans, a1, a2, a3, a4, a5)
      if isTensor(a1) then
         return g
      else
         return torch.sum(elemwiseMul(g, a2))
      end
   end,
   function(g, ans, a1, a2, a3, a4, a5)
      if isTensor(a1) then
         return torch.bmm(g, a3:transpose(3, 2))
      else
         return elemwiseMul(g, a1)
      end
   end,
   function(g, ans, a1, a2, a3, a4, a5)
      if isTensor(a1) then
         return torch.bmm(a2:transpose(3, 2), g)
      elseif isTensor(a3) then
         return torch.bmm(g, a4:transpose(3, 2))
      else
         return torch.sum(elemwiseMul(g, torch.bmm(a4, a5)))
      end
   end,
   function(g, ans, a1, a2, a3, a4, a5)
      if isTensor(a3) then
         return torch.bmm(a3:transpose(3, 2), g)
      else
         return elemwiseMul(torch.bmm(g, a5:transpose(3, 2)), a3)
      end
   end,
   function(g, ans, a1, a2, a3, a4, a5)
      return elemwiseMul(torch.bmm(a4:transpose(3, 2), g), a3)
   end,
}

----------------------------------------------------------------------
-- Functions whose result has no gradient: they may be applied to a Variable that
-- requires a gradient, and the result does not.
----------------------------------------------------------------------
rules.nograd = {}
-- the comparisons broadcast
for _, name in ipairs{'lt', 'le', 'gt', 'ge', 'eq', 'ne'} do
   rules.nograd[name] = {
      fn = function(a, b)
         a, b = broadcast(a, b)
         return torch[name](a, b)
      end,
   }
end
for _, name in ipairs{'all', 'any', 'floor', 'ceil', 'round', 'sign'} do
   rules.nograd[name] = true
end

----------------------------------------------------------------------
-- Queries: they return a plain value (a number, a size, a string), never a Variable.
----------------------------------------------------------------------
rules.query = {}
for _, name in ipairs{'size', 'dim', 'nDimension', 'nElement', 'isSameSizeAs', 'isContiguous', 'isSize',
                      'type', 'totable', 'stride', 'storageOffset', 'isTensor'} do
   rules.query[name] = true
end
rules.query.size = { prepare = dim2 }

return rules

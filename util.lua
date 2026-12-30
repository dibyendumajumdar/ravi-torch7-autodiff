--[[
Helpers used by the gradient rules.

Parts of this file are derived from torch-autograd (src/gradfuns.lua and src/util.lua),
Copyright 2015 Twitter, Inc., licensed under the Apache License, Version 2.0.
Changes: the references to autograd's code generation and tape (Value, DirectNode) are
removed, so every function works on plain tensors and numbers; unbroadcast is rewritten
on top of sumToSize; the in-place variants are dropped.
]]
local util = {}

local isTensor = torch.isTensor

-- Sums g so that it gets the given size (a table of numbers). This is the gradient of
-- expanding a tensor of that size to the size of g: dimensions that were added in front
-- and dimensions of size 1 that were stretched are summed.
function util.sumToSize(g, size)
   local extra = g:dim() - #size
   for _ = 1, extra do
      g = torch.sum(g, 1)
      g = g:dim() > 1 and g:select(1, 1) or g
   end
   if extra > 0 and #size == 0 then
      return torch.sum(g)
   end
   for i = 1, #size do
      if size[i] == 1 and g:size(i) ~= 1 then
         g = torch.sum(g, i)
      end
   end
   local n = 1
   for i = 1, #size do n = n * size[i] end
   if g:nElement() ~= n then
      error('autodiff: a gradient of size ' .. table.concat(g:size():totable(), 'x') ..
            ' cannot be reduced to size ' .. table.concat(size, 'x'))
   end
   return g:contiguous():view(table.unpack(size))
end

-- The gradient g of an operation with result ans, brought to the shape of the argument x.
function util.unbroadcast(g, ans, x)
   if isTensor(x) then
      if not isTensor(g) then
         return x.new(x:size()):fill(g)
      end
      if x:isSameSizeAs(g) then
         return g
      end
      return util.sumToSize(g, x:size():totable())
   elseif isTensor(g) then
      return torch.sum(g)
   else
      return g
   end
end

function util.elemwiseMul(a, b)
   if isTensor(a) and isTensor(b) then
      return torch.cmul(a, b)
   else
      return a * b
   end
end

function util.elemwiseDiv(a, b)
   if isTensor(a) and isTensor(b) then
      return torch.cdiv(a, b)
   elseif isTensor(b) then
      return torch.cdiv(b.new(b:size()):fill(a), b)
   else
      return a / b
   end
end

-- a to the power b, element by element, for tensors and numbers
function util.elemwisePow(a, b)
   if isTensor(a) and isTensor(b) then
      return torch.cpow(a, b)
   elseif isTensor(a) or isTensor(b) then
      return torch.pow(a, b)
   else
      return a ^ b
   end
end

function util.fill(A, b)
   return A.new(A:size()):fill(b)
end

function util.zerosLike(a, b)
   b = b or a
   return a.new(b:size()):zero()
end

-- v where a equals b, 0 elsewhere
function util.setNotEqual(a, b, v)
   local mask = torch.eq(a, b)
   return torch.cmul(v, mask:typeAs(v))
end

function util.selectSliceCopy(g, x, dim, index)
   local out = x.new(x:size()):zero()
   if x:dim() == 1 then
      out[index] = g
   else
      local slice = out:select(dim, index)
      if isTensor(g) then slice:copy(g) else slice:fill(g) end
   end
   return out
end

function util.narrowSliceCopy(g, x, dim, index, size)
   local out = x.new(x:size()):zero()
   out:narrow(dim, index, size):copy(g)
   return out
end

function util.indexAdd(g, x, dim, index)
   local out = x.new(x:size()):zero()
   for i = 1, index:size(1) do
      out:narrow(dim, index[i], 1):add(g:narrow(dim, i, 1))
   end
   return out
end

-- gradient of cat for a table of tensors: one piece of g for each
function util.catTableGradient(g, x, dim)
   dim = dim or x[1]:dim()
   local out = {}
   local currentIndex = 1
   for i = 1, #x do
      local thisSize = x[i]:size(dim)
      out[i] = g:narrow(dim, currentIndex, thisSize)
      currentIndex = currentIndex + thisSize
   end
   return out
end

return util

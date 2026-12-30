--[[
Helpers used by the gradient rules.

Parts of this file are derived from torch-autograd (src/gradfuns.lua and src/util.lua),
Copyright 2015 Twitter, Inc., licensed under the Apache License, Version 2.0.
Changes: the references to autograd's code generation and tape (Value, DirectNode) are
removed, so every function works on plain tensors and numbers; unbroadcast is rewritten
on top of sumToSize; the in-place variants are dropped; the element-wise helpers broadcast.
]]
local util = {}

local isTensor = torch.isTensor

-- x seen with the sizes in `size` (a table, with at least as many dimensions as x): new
-- dimensions are added in front and dimensions of size 1 are stretched. No data is copied:
-- the result shares the storage of x, with stride 0 in the stretched dimensions, as
-- expand does.
local function expandTo(x, size)
   local nd = #size
   local off = nd - x:dim()
   local xstride = x:stride()
   local sizes = torch.LongStorage(nd)
   local strides = torch.LongStorage(nd)
   for i = 1, nd do
      local j = i - off
      sizes[i] = size[i]
      if j < 1 or (x:size(j) == 1 and size[i] ~= 1) then
         strides[i] = 0
      else
         strides[i] = xstride[j]
      end
   end
   return x.new(x:storage(), x:storageOffset(), sizes, strides)
end

--[[ Brings two tensors to a common shape by the rule of NumPy and PyTorch: the shapes are
compared from the last dimension backwards; two sizes fit if they are equal or one of them
is 1; a missing dimension counts as 1. Returns the two tensors, expanded where needed
(without copying). Anything that is not a pair of tensors is returned as it is. ]]
-- true if two tensors, which may be of different types, have the same size
local function sameSize(a, b)
   local nd = a:dim()
   if nd ~= b:dim() then
      return false
   end
   for i = 1, nd do
      if a:size(i) ~= b:size(i) then return false end
   end
   return true
end

function util.broadcast(a, b)
   if not (isTensor(a) and isTensor(b)) then
      return a, b
   end
   if torch.type(a) == torch.type(b) then
      if a:isSameSizeAs(b) then return a, b end
   elseif sameSize(a, b) then
      return a, b
   end
   local da, db = a:dim(), b:dim()
   if da == 0 or db == 0 then
      return a, b
   end
   local nd = math.max(da, db)
   local size = {}
   for i = 1, nd do
      local ia, ib = i - (nd - da), i - (nd - db)
      local sa = ia >= 1 and a:size(ia) or 1
      local sb = ib >= 1 and b:size(ib) or 1
      if sa == sb or sb == 1 then
         size[i] = sa
      elseif sa == 1 then
         size[i] = sb
      else
         error('autodiff: tensors of size ' .. table.concat(a:size():totable(), 'x') .. ' and ' ..
               table.concat(b:size():totable(), 'x') .. ' cannot be broadcast to a common size', 0)
      end
   end
   return expandTo(a, size), expandTo(b, size)
end
local broadcast = util.broadcast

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
      a, b = broadcast(a, b)
      return torch.cmul(a, b)
   else
      return a * b
   end
end

function util.elemwiseDiv(a, b)
   if isTensor(a) and isTensor(b) then
      a, b = broadcast(a, b)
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
      a, b = broadcast(a, b)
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
   a, b = broadcast(a, b)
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

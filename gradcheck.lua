--[[
Numerical check of gradients.

   ok, maxError = gradcheck(f, {tensor1, tensor2, ...} [, opt])

f takes one Variable for each tensor and returns a Variable with one element (or with more,
which are then added up). The gradients from backward() are compared with central
differences on every element of every tensor.

opt.eps        step of the differences (default 1e-6)
opt.tolerance  largest accepted difference (default 1e-5)
opt.only       list of positions: check only these inputs
]]
local Variable = require 'autodiff.Variable'

local function scalar(v)
   local d = Variable.unwrap(v)
   if torch.isTensor(d) then
      return torch.sum(d)
   end
   return d
end

return function(f, inputs, opt)
   opt = opt or {}
   local eps = opt.eps or 1e-6
   local tolerance = opt.tolerance or 1e-5
   local check = {}
   for i = 1, #inputs do check[i] = opt.only == nil end
   for _, i in ipairs(opt.only or {}) do check[i] = true end

   local vars, plain = {}, {}
   for i, t in ipairs(inputs) do
      vars[i] = Variable.new(t, check[i])
      plain[i] = Variable.new(t, false)
   end
   local out = f(table.unpack(vars))
   if not Variable.isVariable(out) or not out.requiresGrad then
      error('gradcheck: the function did not return a Variable that depends on its inputs')
   end
   if torch.isTensor(out.data) and out.data:nElement() ~= 1 then
      out = out:sum()
   end
   out:backward()

   local maxError = 0
   for i, t in ipairs(inputs) do
      if check[i] then
         local analytic = vars[i].grad
         if analytic == nil then
            analytic = t.new(t:size()):zero()
         end
         analytic = analytic:contiguous():view(-1)
         local flat = t:view(-1)
         for k = 1, flat:size(1) do
            local orig = flat[k]
            flat[k] = orig + eps
            local plus = scalar(f(table.unpack(plain)))
            flat[k] = orig - eps
            local minus = scalar(f(table.unpack(plain)))
            flat[k] = orig
            local numeric = (plus - minus) / (2 * eps)
            maxError = math.max(maxError, math.abs(numeric - analytic[k]))
         end
      end
   end
   return maxError <= tolerance, maxError
end

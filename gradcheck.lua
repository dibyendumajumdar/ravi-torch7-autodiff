--[[
Numerical check of gradients.

   ok, maxError = gradcheck(f, {tensor1, tensor2, ...} [, opt])
   ok, maxError = gradcheck(f, model:parameters() [, opt])

f takes one Variable for each tensor and returns a Variable with one element (or with more,
which are then added up). The gradients from backward() are compared with central
differences on every element of the selected tensors. A non-finite derivative or
comparison error returns false, math.huge regardless of the tolerance.

An entry of the list may also be a Variable that requires a gradient, such as a parameter of
a model. It is passed to f as it is (f need not use its arguments: it can call the model),
its tensor is changed in place for the differences and put back, and its gradient is
set anew. If a numerical evaluation raises an error, the perturbed element is restored
before the error is propagated.

opt.eps        step of the differences (default 1e-6)
opt.tolerance  largest accepted difference (default 1e-5); for a gradient larger than 1
               the difference is taken relative to it
opt.only       list of positions: check only these inputs
]]
local Variable = require 'autodiff.Variable'

local function finite(x)
   return x > -math.huge and x < math.huge
end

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
   local tensors = {}
   for i, t in ipairs(inputs) do
      if Variable.isVariable(t) then
         if not t.requiresGrad then
            error('gradcheck: Variable ' .. i .. ' does not require a gradient')
         end
         rawset(t, 'grad', nil)
         vars[i], plain[i], tensors[i] = t, t, t.data
      else
         vars[i] = Variable.new(t, check[i])
         plain[i] = Variable.new(t, false)
         tensors[i] = t
      end
   end
   inputs = tensors
   local state = Variable.state
   local function value(...)
      local previous = state.recording
      state.recording = false
      local ok, r = pcall(f, ...)
      state.recording = previous
      if not ok then error(r, 0) end
      return scalar(r)
   end
   local function evaluatePair(flat, k, orig)
      flat[k] = orig + eps
      local plus = value(table.unpack(plain))
      flat[k] = orig - eps
      local minus = value(table.unpack(plain))
      return plus, minus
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
            local ok, plus, minus = pcall(evaluatePair, flat, k, orig)
            flat[k] = orig
            -- On failure the second result is the error from either evaluation.
            if not ok then error(plus, 0) end
            local numeric = (plus - minus) / (2 * eps)
            local a = analytic[k]
            -- A NaN passed to math.max can leave the previous maximum unchanged.
            if not finite(a) or not finite(numeric) then
               return false, math.huge
            end
            local scale = math.max(1, math.abs(numeric), math.abs(a))
            local err = math.abs(numeric - a) / scale
            if not finite(err) then
               return false, math.huge
            end
            maxError = math.max(maxError, err)
         end
      end
   end
   return maxError <= tolerance, maxError
end

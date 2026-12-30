--[[
autodiff: automatic differentiation for Lua Torch with a PyTorch-like interface.

   local ad = require 'autodiff'
   local x = ad.variable(torch.randn(3, 4), {requiresGrad = true})
   local loss = x:cmul(x):sum()
   loss:backward()
   print(x.grad)

See the README of the package.
]]
require 'torch'

local Variable = require 'autodiff.Variable'

local autodiff = {}

autodiff.Variable = Variable

-- Makes a Variable from a tensor or a number: autodiff.variable(t, {requiresGrad = true})
autodiff.variable = Variable.new
autodiff.isVariable = Variable.isVariable

-- The tensor or number of a Variable; any other value is returned as it is.
autodiff.value = Variable.unwrap

--[[ Runs fn(...) without recording operations, and returns what it returns. Results
computed inside do not require a gradient. The previous state is restored also when fn
raises an error. ]]
function autodiff.noGrad(fn, ...)
   local state = Variable.state
   local previous = state.recording
   state.recording = false
   local results = table.pack(pcall(fn, ...))
   state.recording = previous
   if not results[1] then
      error(results[2], 0)
   end
   return table.unpack(results, 2, results.n)
end

-- true while operations are recorded
function autodiff.isRecording()
   return Variable.state.recording
end

--[[ autodiff.torch.f(...) is torch.f for arguments that may be Variables:
autodiff.torch.cat({a, b}, 1), autodiff.torch.zeros(2, 3), autodiff.torch.sum(x).
Tensors in the result are Variables. ]]
autodiff.torch = setmetatable({}, {
   __index = function(t, name)
      local f = torch[name]
      if type(f) ~= 'function' and not (type(name) == 'string' and require('autodiff.rules').grad[name]) then
         return f
      end
      local w = Variable.wrapTorch(name)
      rawset(t, name, w)
      return w
   end
})

autodiff.gradcheck = require 'autodiff.gradcheck'

-- Runs the tests of the package.
function autodiff.test(tests)
   _G.__autodiff_tests = tests
   torch.include('autodiff', 'test.lua')
end

-- as the other Torch packages do, the package is also a global of its name
_G.autodiff = autodiff

return autodiff

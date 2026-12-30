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
   local results = table.pack(xpcall(fn, function(message)
      -- keep the place of the error: it would be lost when the error is raised again
      if type(message) == 'string' then
         return debug.traceback(message, 2)
      end
      return message
   end, ...))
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

--[[ Makes the functions of the global torch table accept Variables: torch.sum(x),
torch.cat({a, b}, 1). Without it they do not, and x:sum() or autodiff.torch.sum(x) is
to be used.

It replaces every function of the torch table that is also a tensor function by one that
looks at its arguments and passes the call on: to autodiff if there is a Variable among
them, otherwise to the original. So every call of these functions in the whole program,
also from other packages, costs one more function call and a look at the arguments.
autodiff.uninstallGlobal() puts the original functions back. ]]
local notWrapped = { type = true, typename = true, isTensor = true, isStorage = true }

function autodiff.installGlobal()
   local originals = Variable.originals
   if next(originals) ~= nil then
      return
   end
   local rules = require 'autodiff.rules'
   local isVariable = Variable.isVariable
   local tensorFunctions = torch.getmetatable('torch.DoubleTensor')
   local names = {}
   for name, f in pairs(torch) do
      if type(name) == 'string' and type(f) == 'function' and not notWrapped[name] and
         (rules.grad[name] or rules.nograd[name] or rules.query[name] or type(tensorFunctions[name]) == 'function') then
         names[#names + 1] = name
      end
   end
   for _, name in ipairs(names) do
      local original = torch[name]
      originals[name] = original
      local forVariables = Variable.wrapTorch(name)
      torch[name] = function(...)
         for i = 1, select('#', ...) do
            local a = select(i, ...)
            if type(a) == 'table' then
               local mt = getmetatable(a)
               if mt == Variable then
                  return forVariables(...)
               elseif mt == nil then
                  -- a list, as in cat{a, b}
                  for j = 1, #a do
                     if isVariable(a[j]) then
                        return forVariables(...)
                     end
                  end
               end
            end
         end
         return original(...)
      end
   end
end

function autodiff.uninstallGlobal()
   local originals = Variable.originals
   for name, f in pairs(originals) do
      torch[name] = f
   end
   for name in pairs(originals) do
      originals[name] = nil
   end
end

function autodiff.isGlobalInstalled()
   return next(Variable.originals) ~= nil
end

autodiff.gradcheck = require 'autodiff.gradcheck'

-- functions of a network without state: relu, gelu, softmax, crossEntropy ...
autodiff.functional = require 'autodiff.functional'

-- modules: Module, Linear, Embedding, LayerNorm, Dropout, Sequential ..., and wrap
autodiff.nn = require 'autodiff.modules'

-- class(name [, parent]): a new class; see modules.lua
autodiff.class = autodiff.nn.class

-- optimizers: SGD, Adam, AdamW
autodiff.optim = require 'autodiff.optimizers'

-- Runs the tests of the package.
function autodiff.test(tests)
   _G.__autodiff_tests = tests
   torch.include('autodiff', 'test.lua')
end

-- as the other Torch packages do, the package is also a global of its name
_G.autodiff = autodiff

return autodiff

--[[
Speed: one training step of a two layer network (linear, tanh, linear, mean squared error,
plain gradient descent), written three ways:

   nn        modules of the nn package
   autograd  the autograd package in direct mode (optimize = false)
   autodiff  Variables

Run from the command line: lua test/speed.lua
A way whose package is not installed is left out. This file is not installed and is not
part of autodiff.test().
]]
require 'torch'
local ad = require 'autodiff'
local hasNN = pcall(require, 'nn')
local hasAutograd, autograd = pcall(require, 'autograd')

local function measure(step, seconds)
   for _ = 1, 3 do step() end             -- warm up
   collectgarbage()
   local timer = torch.Timer()
   local n = 0
   repeat
      for _ = 1, 10 do step() end
      n = n + 10
   until timer:time().real >= seconds
   return timer:time().real / n * 1e6     -- microseconds for one step
end

local function run(batch, nIn, nHidden, nOut, seconds)
   local lr = 0.01
   local x, y = torch.randn(batch, nIn), torch.randn(batch, nOut)
   local W1, b1 = torch.randn(nIn, nHidden):mul(0.1), torch.zeros(1, nHidden)
   local W2, b2 = torch.randn(nHidden, nOut):mul(0.1), torch.zeros(1, nOut)
   local count = batch * nOut
   local results = {}

   if hasNN then
      local model = nn.Sequential():add(nn.Linear(nIn, nHidden)):add(nn.Tanh()):add(nn.Linear(nHidden, nOut))
      local criterion = nn.MSECriterion()
      results.nn = measure(function()
         model:zeroGradParameters()
         local out = model:forward(x)
         criterion:forward(out, y)
         model:backward(x, criterion:backward(out, y))
         model:updateParameters(lr)
      end, seconds)
   end

   if hasAutograd then
      local params = { W1 = W1:clone(), b1 = b1:clone(), W2 = W2:clone(), b2 = b2:clone() }
      local function f(p, input, target)
         local h = torch.tanh(input * p.W1 + torch.expand(p.b1, batch, nHidden))
         local out = h * p.W2 + torch.expand(p.b2, batch, nOut)
         return torch.sum(torch.pow(out - target, 2)) / count
      end
      local df = autograd(f, { optimize = false })
      results.autograd = measure(function()
         local grads = df(params, x, y)
         for k, p in pairs(params) do p:add(-lr, grads[k]) end
      end, seconds)
   end

   do
      local opt = { requiresGrad = true }
      local p = { ad.variable(W1:clone(), opt), ad.variable(b1:clone(), opt),
                  ad.variable(W2:clone(), opt), ad.variable(b2:clone(), opt) }
      local X, Y = ad.variable(x), ad.variable(y)
      results.autodiff = measure(function()
         local h = (X * p[1] + p[2]):tanh()
         local out = h * p[3] + p[4]
         local loss = (out - Y):pow(2):sum() / count
         for i = 1, 4 do p[i]:zeroGrad() end
         loss:backward()
         for i = 1, 4 do p[i].data:add(-lr, p[i].grad) end
      end, seconds)
   end

   io.write(string.format('batch %4d, sizes %4d - %4d - %4d:', batch, nIn, nHidden, nOut))
   for _, name in ipairs{ 'nn', 'autograd', 'autodiff' } do
      if results[name] then
         io.write(string.format('  %s %9.1f us', name, results[name]))
      end
   end
   if results.autograd then
      io.write(string.format('  autodiff / autograd %.2f', results.autodiff / results.autograd))
   end
   if results.nn then
      io.write(string.format('  autodiff / nn %.2f', results.autodiff / results.nn))
   end
   io.write('\n')
end

local seconds = tonumber(arg and arg[1]) or 2
print('threads: ' .. torch.getnumthreads())
run(1, 4, 8, 2, seconds)             -- tiny: the cost of the bookkeeping
run(16, 32, 64, 10, seconds)
run(64, 384, 1536, 384, seconds)     -- the widths of a small GPT

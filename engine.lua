--[[
backward(): computes gradients by walking the graph of Variables back from a result.

Every recorded result has a gradFn with a sequence number that grows in the order of
computation. Visiting the results in descending order of that number is a valid reverse
order: a result is visited after everything that was computed from it.
]]
local Variable = require 'autodiff.Variable'

local isTensor = torch.isTensor
local isVariable = Variable.isVariable
local FREED = Variable.FREED

local engine = {}

-- Adds a contribution to the gradient gathered for v. The first contribution is kept as
-- it is (it may share memory with other gradients), so later ones make a new value.
local function accumulate(pending, v, update)
   local p = pending[v]
   if p == nil then
      pending[v] = update
   elseif isTensor(p) and isTensor(update) then
      pending[v] = torch.add(p, update)
   else
      pending[v] = p + update
   end
end

--[[ The Variable that a result with sequence number seq used as its argument a. Normally a
itself. After x[k] = v the Variable x stands for the new value and has a later sequence
number; the value used before is in gradFn.replaced. ]]
local function resolve(a, seq)
   local gf = rawget(a, 'gradFn')
   while gf and gf ~= FREED and gf.seq > seq do
      a = gf.replaced
      if a == nil then
         error('autodiff: internal error: an argument is newer than its result')
      end
      gf = rawget(a, 'gradFn')
   end
   return a
end

local function tableHasVariable(t)
   if type(t) ~= 'table' or isVariable(t) or isTensor(t) then
      return false
   end
   for j = 1, #t do
      if isVariable(t[j]) then return true end
   end
   return false
end

--[[ Computes the gradient of `root` with respect to every leaf Variable that requires one
and adds it to the leaf's `grad` field.

gradOutput: the gradient with respect to root itself. May be left out when root holds one
number (then it is 1); needed when root is a tensor with more elements.
opt.retainGraph: keep the graph, so that backward can be called again through it.
]]
function engine.backward(root, gradOutput, opt)
   if type(gradOutput) == 'table' and not isTensor(gradOutput) and not isVariable(gradOutput) and opt == nil then
      gradOutput, opt = nil, gradOutput
   end
   opt = opt or {}
   if not isVariable(root) then
      error('autodiff: backward needs a Variable', 2)
   end
   if not root.requiresGrad then
      error('autodiff: backward called on a Variable that does not require a gradient ' ..
            '(nothing it was computed from requires one)', 2)
   end
   if rawget(root, 'gradFn') == FREED then
      error('autodiff: the graph of this Variable was freed by an earlier backward(); ' ..
            'pass {retainGraph = true} to the first call to go through it twice', 2)
   end
   if isVariable(gradOutput) then
      gradOutput = gradOutput.data
   end
   if gradOutput == nil then
      local d = root.data
      if isTensor(d) then
         if d:nElement() ~= 1 then
            error('autodiff: backward without a gradient needs a result with one element; this one has size ' ..
                  table.concat(d:size():totable(), 'x') .. '. Reduce it, for example with sum(), or pass a gradient.', 2)
         end
         gradOutput = d.new(d:size()):fill(1)
      else
         gradOutput = 1
      end
   end

   -- collect the recorded results that root depends on
   local nodes, seen = {}, {}
   local stack = { root }
   while #stack > 0 do
      local v = table.remove(stack)
      local gf = rawget(v, 'gradFn')
      if gf and not seen[v] then
         seen[v] = true
         if gf == FREED then
            error('autodiff: part of the graph was freed by an earlier backward(); ' ..
                  'pass {retainGraph = true} to that call to go through it twice', 2)
         end
         nodes[#nodes + 1] = v
         for i = 1, gf.n do
            local a = gf.args[i]
            if isVariable(a) then
               a = resolve(a, gf.seq)
               if a.requiresGrad then stack[#stack + 1] = a end
            elseif tableHasVariable(a) then
               for j = 1, #a do
                  if isVariable(a[j]) then
                     local e = resolve(a[j], gf.seq)
                     if e.requiresGrad then stack[#stack + 1] = e end
                  end
               end
            end
         end
      end
   end
   table.sort(nodes, function(a, b) return a.gradFn.seq > b.gradFn.seq end)

   local pending = { [root] = gradOutput }
   local leaves, isLeafSeen = {}, {}
   local function give(v, update)
      if update == nil then return end
      accumulate(pending, v, update)
      if rawget(v, 'gradFn') == nil and not isLeafSeen[v] then
         isLeafSeen[v] = true
         leaves[#leaves + 1] = v
      end
   end

   for _, node in ipairs(nodes) do
      local g = pending[node]
      pending[node] = nil
      if g ~= nil then
         local gf = node.gradFn
         local rule = gf.rule
         for i = 1, gf.n do
            local a = gf.args[i]
            if isVariable(a) then
               a = resolve(a, gf.seq)
               if a.requiresGrad then
                  local r = rule[i]
                  if r == nil then
                     error("autodiff: '" .. gf.name .. "' has no gradient for its argument " .. i)
                  end
                  give(a, r(g, node.data, table.unpack(gf.values, 1, gf.n)))
               end
            elseif tableHasVariable(a) then
               local r = rule[i]
               if r == nil then
                  error("autodiff: '" .. gf.name .. "' has no gradient for its argument " .. i)
               end
               local updates = r(g, node.data, table.unpack(gf.values, 1, gf.n))
               for j = 1, #a do
                  if isVariable(a[j]) then
                     local e = resolve(a[j], gf.seq)
                     if e.requiresGrad then give(e, updates[j]) end
                  end
               end
            end
         end
      end
   end

   -- root itself may be a leaf
   if rawget(root, 'gradFn') == nil then
      leaves[#leaves + 1] = root
   end

   for _, leaf in ipairs(leaves) do
      local p = pending[leaf]
      local old = rawget(leaf, 'grad')
      if isTensor(leaf.data) then
         if not isTensor(p) then
            p = leaf.data.new(leaf.data:size()):fill(p)
         end
         if old == nil then
            rawset(leaf, 'grad', p:clone())
         else
            old:add(p)
         end
      else
         if isTensor(p) then p = torch.sum(p) end
         rawset(leaf, 'grad', (old or 0) + p)
      end
   end

   if not opt.retainGraph then
      for _, node in ipairs(nodes) do
         rawset(node, 'gradFn', FREED)
      end
   end
end

return engine

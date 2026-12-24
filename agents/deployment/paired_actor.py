"""Neural two-row policy; no simulation, solver, repair or candidate ranking."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from agents.deployment.actor import State
from agents.deployment.flow import Traffic
from agents.deployment.paired_distribution import PairGeometry, draw_positions, replay_positions

def tensor(x):
    array = np.asarray(x)
    if not array.flags.writeable:
        array = array.copy()
    return torch.as_tensor(array, dtype=torch.float32)

class Graph(nn.Module):
    """Each policy head has its own history and directed graph encoder."""
    def __init__(self, catalog, routes, dim):
        super().__init__()
        self.register_buffer('service', torch.tensor(catalog.stages[:, 0], dtype=torch.long))
        self.register_buffer('stage', tensor(catalog.stages[:, [1,2,6,7]])/tensor([3,3,22,328]))
        self.register_buffer('need', torch.tensor(catalog.stages[:,6:8],dtype=torch.int64))
        self.register_buffer('paths', tensor(routes))
        self.register_buffer('seconds', tensor(routes @ (1/catalog.links[:,2])))
        same = catalog.stages[:,0,None] == catalog.stages[None,:,0]
        self.register_buffer('dag',tensor(same*(catalog.stages[:,1,None]-catalog.stages[None,:,1])))
        self.history = nn.GRU(16,dim,batch_first=True)
        self.node = nn.Linear(dim+7,dim)
        self.stage_in = nn.Linear(8,dim)
        self.forecast = nn.Linear(21,dim)
        self.forecast_forward = nn.Linear(21,4,bias=False)
        self.forecast_reverse = nn.Linear(21,4,bias=False)
        self.edge = nn.Linear(7,4,bias=False)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(dim,4,2*dim,dropout=0.,batch_first=True,norm_first=True) for _ in range(3)])
        self.norm = nn.LayerNorm(dim)

    def forward(self,state,matrix,predictions):
        x = tensor(matrix)
        history = tensor(state.history).permute(1,0,2,3).reshape(32,24,16)[:,:max(1,state.valid)]
        h = self.history(history)[1][-1]
        free = tensor(state.caps-matrix.T@self.need.numpy())
        nodes = self.node(torch.cat([h,tensor(state.nodes),free/tensor([32,400])],-1))
        demand = tensor(state.history[:max(1,state.valid)]).mean((0,1))[self.service]
        stages = self.stage_in(torch.cat([self.stage,tensor(state.work),demand],-1))
        predicted = self.forecast(predictions)
        nodes,stages = nodes+predicted.mean(0),stages+predicted.mean(1)
        features = torch.zeros(54,54,7)
        features[:22,:22,0] = self.dag
        features[22:,22:,1] = self.seconds
        features[22:,22:,2] = self.paths@tensor(state.links)
        features[:22,22:,3],features[22:,:22,4] = x,x.T
        previous = tensor(state.previous)
        features[:22,22:,5],features[22:,:22,6] = previous,previous.T
        bias = self.edge(features).permute(2,0,1)
        # Preserve stage-host prediction interactions in attention relations.
        # Token marginals above alone erase zero-row/zero-column-sum changes.
        forward = self.forecast_forward(predictions).permute(2,0,1)
        reverse = self.forecast_reverse(predictions).permute(2,1,0)
        bias = bias+F.pad(forward,(22,0,0,32))+F.pad(reverse,(0,32,22,0))
        z = torch.cat([stages,nodes])[None]
        for layer in self.layers:
            # Keep generation and differentiable replay on the same explicit
            # attention path.  Encoder/SDPA inference fast paths can otherwise
            # change float32 rounding when gradient recording is disabled.
            normalized = layer.norm1(z)
            attention,_ = layer.self_attn(normalized,normalized,normalized,
                                           attn_mask=bias,need_weights=True)
            z = z+layer.dropout1(attention)
            hidden = layer.norm2(z)
            feedforward = layer.linear2(layer.dropout(layer.activation(layer.linear1(hidden))))
            z = z+layer.dropout2(feedforward)
        z = self.norm(z[0])
        return z[:22],z[22:]

class FlowPredictor(nn.Module):
    def __init__(self,catalog,routes,dim):
        super().__init__()
        self.register_buffer('service',torch.tensor(catalog.stages[:,0],dtype=torch.long))
        self.stage = nn.Embedding(22,dim)
        self.input = nn.Linear(9,dim)
        self.traffic = Traffic(catalog,routes,dim)

    def prepare(self,state):
        h = tensor(state.history[:max(1,state.valid)]).mean(0).permute(1,0,2)[self.service]
        features = torch.cat([h,tensor(state.nodes)[None].expand(22,-1,-1),tensor(state.work)[:,None].expand(-1,32,-1)],-1)
        return self.traffic.prepare([state],(self.input(features)+self.stage.weight[:,None])[None])

    @torch.no_grad()
    def features(self,state,matrix):
        return self.traffic.features(self.prepare(state),torch.as_tensor(matrix[None],dtype=torch.bool))[0]

    def loss(self,state,matrix,target):
        p = self.traffic.project(self.prepare(state),torch.as_tensor(matrix[None],dtype=torch.bool),True)
        return (F.mse_loss(p.dispatch.log1p(),tensor(target[0])[None].log1p())+
                F.mse_loss(p.entries.log1p(),tensor(target[1])[None].log1p())+
                F.mse_loss(p.shared,tensor(target[2])[None]))

class PairHead(nn.Module):
    def __init__(self,catalog,routes,dim):
        super().__init__()
        self.encoder = Graph(catalog,routes,dim)
        self.output = nn.Sequential(nn.Linear(3*dim+1,dim),nn.SiLU(),nn.Linear(dim,1))
    def forward(self,state,matrix,predictions,pairs,terminal):
        stages,nodes = self.encoder(state,matrix,predictions)
        left,right = stages[pairs[:,0]],stages[pairs[:,1]]
        return self.output(torch.cat([left+right,left*right,nodes.mean(0).expand(len(pairs),-1),torch.full((len(pairs),1),float(terminal))],-1)).flatten()

class CountHead(nn.Module):
    def __init__(self,catalog,routes,dim):
        super().__init__()
        self.encoder = Graph(catalog,routes,dim)
        self.output = nn.Sequential(nn.Linear(3*dim,2*dim),nn.SiLU(),nn.Linear(2*dim,1024))
    def forward(self,state,matrix,predictions,pair):
        stages,nodes = self.encoder(state,matrix,predictions)
        return self.output(torch.cat([stages[pair].flatten(),nodes.mean(0)]))

class PositionHead(nn.Module):
    def __init__(self,catalog,routes,dim):
        super().__init__()
        self.encoder = Graph(catalog,routes,dim)
        self.cover = nn.Sequential(nn.Linear(2*dim,dim),nn.SiLU(),nn.Linear(dim,1))
        # Preserve node identities while marking the partial rows, physical
        # categories, and nodes remaining in the external processing order.
        self.partial = nn.Linear(6,dim)
        self.set_attention = nn.MultiheadAttention(dim,4,dropout=0.,batch_first=True)
        self.place = nn.Sequential(nn.Linear(6*dim+5,2*dim),nn.SiLU(),nn.Linear(2*dim,4))
    def coverage(self,context,stage):
        stages,nodes = context
        return self.cover(torch.cat([stages[stage].expand(32,-1),nodes],-1)).flatten()
    def callback(self,context,pair,counts,node_order,allowed):
        stages,nodes = context
        order = np.asarray(node_order,dtype=np.int64)
        if order.shape!=(32,) or not np.array_equal(np.sort(order),np.arange(32)):
            raise ValueError('position callback requires the complete node order')
        categories = np.asarray(allowed,dtype=bool)
        if categories.shape!=(32,4):
            raise ValueError('position callback requires the physical category mask')
        rank = np.empty(32,dtype=np.int64)
        rank[order] = np.arange(32)
        def logits(node,partial,remaining):
            rows = tensor(partial)
            future = tensor(rank>rank[node])
            tags = torch.cat([rows.T,tensor(categories[:,1:]),future[:,None]],-1)
            tagged = nodes+self.partial(tags)
            queries = stages[pair]+nodes[node]
            keys = tagged[None]
            assigned,_ = self.set_attention(queries[None],keys,keys,need_weights=True)
            future_pool = (future[:,None]*nodes).sum(0)/future.sum().clamp_min(1)
            scalars = tensor([*counts,*remaining,float(future.sum())])/32
            return self.place(torch.cat([stages[pair].flatten(),nodes[node],
                                         assigned[0].flatten(),future_pool,scalars]))
        return logits

def _category_log_probs(logits,mask):
    allowed = torch.as_tensor(mask,dtype=torch.bool)
    if logits.ndim!=1 or allowed.shape!=logits.shape or not bool(allowed.any()):
        raise ValueError('invalid categorical support')
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError('nonfinite actor logits')
    return logits.double().masked_fill(~allowed,-torch.inf).log_softmax(-1)

def categorical(logits,mask,rng,probe):
    allowed = torch.as_tensor(mask,dtype=torch.bool)
    lp = _category_log_probs(logits,mask)
    uniform = bool(probe and rng.random()<.5)
    p = (allowed.float()/allowed.sum() if uniform else lp.exp()).detach().numpy().astype(float)
    p /= p.sum()
    action = int(rng.choice(len(p),p=p))
    return action,float(lp[action].detach()),float(-np.log(np.count_nonzero(mask)))

@dataclass
class Deployment:
    action: np.ndarray
    trace: list
    logp: float

class PairedAgentD(nn.Module):
    def __init__(self,catalog,routes,seed,dim=64):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.pair = PairHead(catalog,routes,dim)
            self.quantity = CountHead(catalog,routes,dim)
            self.position = PositionHead(catalog,routes,dim)
            self.flow = FlowPredictor(catalog,routes,dim)
        self.register_buffer('need',torch.tensor(catalog.stages[:,6:8],dtype=torch.int64))

    def rng(self,key,channel,slot=0):
        return np.random.default_rng(np.random.SeedSequence([*key,channel,slot]))

    def predictions(self,state,matrix):
        return self.flow.features(state,matrix)

    def geometry(self,state,matrix,pair):
        other = matrix.copy()
        other[pair] = 0
        return PairGeometry(state.caps-other.T@self.need.numpy(),self.need.numpy()[pair])

    def audit(self,state,matrix):
        if (matrix.shape!=(22,32) or matrix.dtype!=np.uint8 or not np.isin(matrix,[0,1]).all()
            or (matrix.sum(1)<1).any() or (matrix.T@self.need.numpy()>state.caps).any()):
            raise ArithmeticError('neural deployment failed independent legality audit')

    @torch.no_grad()
    def generate(self,state,key,*,intervention=None,continuation_seed=None):
        """Training-only intervention=(trace index, fresh probe seed).

        With an intervention, continuation_seed replaces neural innovations
        strictly after that record.  Paired branches use the same independent
        continuation seed, not the reservoir trajectory's future draws.
        Coverage order and per-block node orders remain conditional external
        variables derived from key; adaptive pair choices are neural draws.
        """
        matrix = np.zeros((22,32),np.uint8)
        if (state.caps>=self.need.numpy().max(0)).all(1).sum()<22:
            raise ValueError('coverage premise requires at least 22 universal nodes')
        records = []
        def start(kind,slot,**extra):
            record = dict(kind=kind,slot=slot,matrix=matrix.copy(),**extra)
            probe = intervention is not None and len(records)==intervention[0]
            source = key
            if probe:
                source = [*key,intervention[1]]
            elif (intervention is not None and continuation_seed is not None
                  and len(records)>intervention[0]):
                source = [*key,continuation_seed]
            rng = self.rng(source,93 if probe else 19,len(records))
            return record,rng,probe
        def add(record,action,lp,ulp):
            record.update(action=action,old_logp=lp,uniform_logp=ulp)
            records.append(record)
        order = self.rng(key,1).permutation(22)
        for slot,stage in enumerate(order):
            record,rng,probe = start('cover',slot,stage=int(stage))
            context = self.position.encoder(state,matrix,self.predictions(state,matrix))
            mask = (state.caps-matrix.T@self.need.numpy()>=self.need.numpy()[stage]).all(1)
            action,lp,ulp = categorical(self.position.coverage(context,stage),mask,rng,probe)
            add(record,action,lp,ulp)
            matrix[stage,action] = 1
        remaining = list(range(22))
        for slot in range(12):
            terminal = slot==11
            candidates = list(range(22)) if terminal else remaining
            pairs = np.array([(i,j) for i in candidates for j in candidates if i<j])
            record,rng,probe = start('pair',slot,candidates=candidates.copy(),terminal=terminal)
            pred = self.predictions(state,matrix)
            logits = self.pair(state,matrix,pred,pairs,terminal)
            chosen,lp,ulp = categorical(logits,np.ones(len(pairs),bool),rng,probe)
            pair = pairs[chosen].tolist()
            add(record,chosen,lp,ulp)
            if not terminal:
                remaining = [i for i in remaining if i not in pair]
            geometry = self.geometry(state,matrix,pair)
            if terminal:
                counts = matrix[pair].sum(1).astype(int).tolist()
            else:
                record,rng,probe = start('count',slot,pair=pair)
                chosen,lp,ulp = categorical(self.quantity(state,matrix,pred,pair),geometry.count_mask().ravel(),rng,probe)
                counts = [chosen//32+1,chosen%32+1]
                add(record,chosen,lp,ulp)
            node_order = self.rng(key,3,slot).permutation(32).tolist()
            record,rng,probe = start('terminal_place' if terminal else 'place',slot,pair=pair,counts=counts,node_order=node_order)
            context = self.position.encoder(state,matrix,pred)
            drawn = draw_positions(geometry,counts,node_order,self.position.callback(context,pair,counts,node_order,geometry.allowed),rng,uniform_mix=.5 if probe else 0.)
            add(record,drawn.record,drawn.old_logp,drawn.uniform_logp)
            matrix[pair] = drawn.matrix
        self.audit(state,matrix)
        return Deployment(matrix,records,sum(r['old_logp'] for r in records))

    def score(self,state,record):
        matrix,kind = record['matrix'],record['kind']
        pred = self.predictions(state,matrix)
        if kind=='cover':
            context = self.position.encoder(state,matrix,pred)
            mask = (state.caps-matrix.T@self.need.numpy()>=self.need.numpy()[record['stage']]).all(1)
            logits = self.position.coverage(context,record['stage'])
        elif kind=='pair':
            ids = record['candidates']
            pairs = np.array([(i,j) for i in ids for j in ids if i<j])
            logits = self.pair(state,matrix,pred,pairs,record['terminal'])
            mask = np.ones(len(pairs),bool)
        elif kind=='count':
            logits = self.quantity(state,matrix,pred,record['pair'])
            mask = self.geometry(state,matrix,record['pair']).count_mask().ravel()
        else:
            context = self.position.encoder(state,matrix,pred)
            geometry = self.geometry(state,matrix,record['pair'])
            result = replay_positions(geometry,record['action'],self.position.callback(context,record['pair'],record['counts'],record['node_order'],geometry.allowed))
            return result.policy_logp
        return _category_log_probs(logits,mask)[record['action']]

    def act(self,obs,valid,frame,key):
        return self.generate(State.read(obs,valid,frame),key)

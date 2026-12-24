"""Undiscounted online ledger. No value estimates and no local GS renumbering."""
from dataclasses import dataclass, field
import math

from training.live166 import GS, N0, AREA_LIMIT


@dataclass
class Ledger:
    task: str
    periods: int = 168
    time: float = 0.
    area: float = 0.
    arrived: int = 0
    records: list = field(default_factory=list)
    pending: dict | None = None
    terminal: dict | None = None
    segment_start: int = 1
    offset: int = 0

    @classmethod
    def fragment(cls,task,periods,first,area,arrived):
        """Independent replay at a completed, nonterminal decision boundary."""
        if not 1<=first<=periods or not 0<=area<=AREA_LIMIT or arrived<0 or (
                first==1 and (area or arrived)):
            raise ValueError("invalid boundary cursor")
        return cls(task,periods,(first-1)*GS,area,arrived,
                   segment_start=first,offset=first-1)

    def begin(self,gs,action):
        if (self.pending is not None or self.terminal is not None or
                gs!=self.offset+len(self.records)+1 or not 1<=gs<=self.periods or
                self.time!=(gs-1)*GS or not action):
            raise ValueError("duplicate, nonadjacent or post-terminal action")
        self.pending = dict(task=self.task,gs=gs,action=action,start=self.time,
                            area0=self.area,segment=self.segment_start)

    def post(self,gs,action,start,area0,end,area,arrived,pending,reason,done):
        p = self.pending
        if (not p or gs!=p["gs"] or action!=p["action"] or
                (start,area0)!=(self.time,self.area) or not start<end<=start+GS or
                not area0<=area<=AREA_LIMIT+1e-4 or reason not in (0,1,2,3) or
                arrived<self.arrived or not 0<=pending<=arrived):
            raise ValueError("inconsistent physical transition")
        T = self.periods*GS
        if ((start>=T and arrived!=self.arrived) or (done and area>AREA_LIMIT) or
                (done and (reason or pending or end<T)) or
                (not (done or reason) and (end!=start+GS or (end>=T and not pending)))):
            raise ValueError("partial advance, false terminal or scored background")
        self.time,self.area,self.arrived = end,area,arrived
        if not (reason or done) and end>=T:
            return None  # hold the actual final action across any number of drain calls
        physical = (area-p["area0"])/N0
        extra = 0.
        if reason or done:
            cost = 30*(1+2*T/(T+end)) if reason else area/N0
            extra = cost-area/N0 if reason else 0.
            self.terminal = dict(cost=cost,f=int(bool(reason)),reason=reason,time=end)
        row = dict(p,end=end,area1=area,physical=physical,extra=extra,c=physical+extra,
                   f=int(bool(reason)),reason=reason,tail=start>=T,done=bool(done),
                   terminal=self.terminal is not None)
        self.records.append(row)
        self.pending = None
        return row

    def cut(self):
        if self.pending is not None or self.offset+len(self.records)<self.segment_start:
            raise ValueError("no complete segment")
        rows = self.records[self.segment_start-1-self.offset:]
        self.segment_start = self.offset+len(self.records)+1
        return dict(rows=rows,bootstrap=self.terminal is None,terminal=self.terminal)

    def returns(self,lam):
        if self.terminal is None or not math.isfinite(lam) or lam<0:
            raise ValueError("true suffix unavailable or invalid multiplier")
        return [(r["area0"]/N0-self.terminal["cost"]-lam*self.terminal["f"])
                for r in self.records]

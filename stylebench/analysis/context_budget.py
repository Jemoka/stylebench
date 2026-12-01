"""Reserve input tokens for the edit, function and its observed calling context."""


class ContextBudget:
    weights={"header":.15,"removed":.13,"added":.20,"callers":.18,"callees":.05,"environment":.12,"function":.17}
    priority=("added","callers","function","environment","removed","header","callees")

    def __init__(self,limit,omission):
        if limit<64:raise ValueError("A sectioned source context needs at least 64 tokens")
        self.limit=limit
        self.omission=list(omission)

    def __call__(self,sections):
        missing=set(sections)-self.weights.keys()
        if missing:raise ValueError(f"Unknown context sections: {missing}")
        sizes={k:min(len(v),int(self.limit*self.weights[k])) for k,v in sections.items()}
        remaining=self.limit-sum(sizes.values())
        while remaining:
            available=[k for k in self.priority if k in sections and sizes[k]<len(sections[k])]
            if not available:break
            extra=max(1,remaining//len(available))
            for k in available:
                amount=min(extra,remaining,len(sections[k])-sizes[k])
                sizes[k]+=amount;remaining-=amount
        tokens=[]
        for k in self.weights:
            if k not in sections:continue
            piece=sections[k];n=sizes[k]
            if len(piece)<=n or n<len(self.omission)+4:
                tokens.extend(piece[:n])
            else:
                room=n-len(self.omission);tail=max(1,room//4)
                tokens.extend(piece[:room-tail]);tokens.extend(self.omission);tokens.extend(piece[-tail:])
        return tokens

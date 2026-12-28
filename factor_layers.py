"""Allocate two smaller maps instead of ever rebuilding the dense matrix at inference."""
from torch import nn
class Factor(nn.Module):
    def __init__(self,inputs,outputs,rank):
        super().__init__()
        if not 0<rank<min(inputs,outputs):raise ValueError('Invalid factor rank')
        self.reduce=nn.Linear(inputs,rank,bias=False)
        self.expand=nn.Linear(rank,outputs,bias=True)
    def forward(self,x):
        return self.expand(self.reduce(x))
def configure(module,ranks,scope):
    for name,rank in ranks.items():
        if not name.startswith(scope+'.'):continue
        key=name[len(scope)+1:]
        layer=module.get_submodule(key)
        if not isinstance(layer,nn.Linear):raise TypeError(key)
        path,_,attr=key.rpartition('.')
        setattr(module.get_submodule(path),attr,Factor(layer.in_features,layer.out_features,rank))

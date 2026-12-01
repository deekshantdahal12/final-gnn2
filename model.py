import torch
import torch.nn as nn
from torch_geometric.nn import HeteroConv, GATv2Conv


class BankFraudHGAT(nn.Module):
    """Heterogeneous GAT for bank-account fraud (Final-GNN2).

    Same core concept as Final-GNN: Application <-> {Device, Email, Zip, Behavior} hub graph,
    attention-based message passing per relation, aggregated with HeteroConv.
    Upgrades:
      * GATv2 attention (dynamic attention, strictly more expressive than GAT)
      * per-node-type input projection so hubs and applications live in one space
      * residual + LayerNorm after every layer (stable training, no over-smoothing)
      * jumping-knowledge readout (concat every layer's Application embedding)
      * ego branch: an MLP on the application's own features, concatenated to the graph
        embedding. Fraudsters camouflage themselves among benign neighbours, so the model
        must be able to fall back on the node's own features (CARE-GNN / H2-FDetector idea).
    """

    def __init__(self, metadata, in_dims, hidden_dim=128, heads=4, num_layers=2,
                 dropout=0.3, attn_dropout=0.1):
        super().__init__()
        node_types, edge_types = metadata
        assert hidden_dim % heads == 0
        self.num_layers = num_layers
        self.proj = nn.ModuleDict({
            nt: nn.Sequential(nn.Linear(in_dims[nt], hidden_dim), nn.LayerNorm(hidden_dim),
                              nn.GELU(), nn.Dropout(dropout))
            for nt in node_types})
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(HeteroConv({
                et: GATv2Conv((hidden_dim, hidden_dim), hidden_dim // heads, heads=heads,
                              concat=True, dropout=attn_dropout, add_self_loops=False,
                              share_weights=False)
                for et in edge_types}, aggr="sum"))
            self.norms.append(nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in node_types}))
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        a_in = in_dims["Application"]
        self.ego = nn.Sequential(nn.Linear(a_in, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        jk_dim = hidden_dim * (num_layers + 1) + hidden_dim
        self.head = nn.Sequential(nn.Linear(jk_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden_dim, 1))

    def forward(self, x_dict, edge_index_dict):
        x_app = x_dict["Application"]
        h = {nt: self.proj[nt](x) for nt, x in x_dict.items()}
        jk = [h["Application"]]
        for conv, norm in zip(self.convs, self.norms):
            out = conv(h, edge_index_dict)
            h = {nt: norm[nt](h[nt] + self.dropout(self.act(out[nt]))) if nt in out else h[nt]
                 for nt in h}
            jk.append(h["Application"])
        z = torch.cat(jk + [self.ego(x_app)], dim=-1)
        return self.head(z).squeeze(-1)

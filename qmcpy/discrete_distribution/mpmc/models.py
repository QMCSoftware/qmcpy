import torch
from torch import nn
from torch_geometric.nn import MessagePassing, InstanceNorm

try:
    from torch_geometric.nn import radius_graph as _tg_radius_graph
except ImportError:
    _tg_radius_graph = None

from .utils import (
    L2star, L2ctr, L2ext, L2per, L2sym, L2mix,
    L2star_weighted, L2ctr_weighted, L2sym_weighted, L2per_weighted,
    L2ext_weighted, L2mix_weighted,
)


_MAX_RADIUS_NEIGHBORS = 32
_RADIUS_SEARCH_BLOCK_SIZE = 256


def radius_graph(x, r, batch=None, loop=False):
    """Build source-to-target radius edges with up to 32 neighbors per target.

    Prefer PyG's compiled operator. When it is unavailable, use the nearest
    points inside the radius in the same batch, breaking ties by input order.
    """
    if _tg_radius_graph is not None:
        try:
            return _tg_radius_graph(
                x, r=r, batch=batch, loop=loop, max_num_neighbors=_MAX_RADIUS_NEIGHBORS
            )
        except (ImportError, AttributeError, NotImplementedError, OSError):
            pass
        except RuntimeError as error:
            # Some builds report a missing registered operator as a runtime error.
            message = str(error)
            if "pyg::radius" not in message and "torch_cluster::radius" not in message:
                raise
    return _fallback_radius_graph(x, r, batch, loop)


@torch.no_grad()
def _fallback_radius_graph(x, radius, batch, loop):
    nodes = torch.arange(len(x), device=x.device)
    if len(nodes) == 0:
        return nodes.reshape(2, 0)

    edges = []
    # Limit the temporary distance and sorting matrices to a block of targets.
    for targets in nodes.split(_RADIUS_SEARCH_BLOCK_SIZE):
        distances = torch.cdist(
            x[targets], x, compute_mode="donot_use_mm_for_euclid_dist"
        )
        eligible = distances < radius
        if batch is not None:
            eligible &= batch[targets, None] == batch[None, :]
        distances.masked_fill_(~eligible, torch.inf)

        rows = torch.arange(len(targets), device=x.device)
        if loop:
            # Keep the self edge within the cap even if other points coincide.
            self_distances = distances[rows, targets]
            distances[rows, targets] = self_distances.masked_fill(
                eligible[rows, targets], -1.0
            )
        else:
            distances[rows, targets] = torch.inf

        sources = distances.argsort(dim=1, stable=True)[:, :_MAX_RADIUS_NEIGHBORS]
        keep = distances.gather(1, sources).isfinite()
        edges.append(torch.stack((sources[keep], targets[:, None].expand_as(sources)[keep])))

    return torch.cat(edges, dim=1)


class MPNN_layer(MessagePassing):
    """One message-passing neural network layer used by `MPMC_net`.

    Implements `torch_geometric.nn.MessagePassing`'s `message`/`update`
    interface: each node aggregates messages from its neighbors (from the
    `edge_index` graph built in `MPMC_net`) and updates its own features.
    """

    def __init__(self, ninp, nhid) -> None:
        super(MPNN_layer, self).__init__()
        self.ninp = ninp
        self.nhid = nhid

        self.message_net_1 = nn.Sequential(nn.Linear(2 * ninp, nhid),
                                           nn.ReLU()
                                           )
        self.message_net_2 = nn.Sequential(nn.Linear(nhid, nhid),
                                           nn.ReLU()
                                           )
        self.update_net_1 = nn.Sequential(nn.Linear(ninp + nhid, nhid),
                                          nn.ReLU()
                                          )
        self.update_net_2 = nn.Sequential(nn.Linear(nhid, nhid),
                                          nn.ReLU()
                                          )
        self.norm = InstanceNorm(nhid)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Propagate messages over the graph and instance-normalize the result.

        Args:
            x (torch.Tensor): Node features, shape `(num_nodes, ninp)`.
            edge_index (torch.Tensor): Graph connectivity, shape `(2, num_edges)`.
            batch (torch.Tensor): Batch assignment for each node, shape `(num_nodes,)`.

        Returns:
            torch.Tensor: Updated, normalized node features, shape `(num_nodes, nhid)`.
        """
        x = self.propagate(edge_index, x=x)
        x = self.norm(x, batch)
        return x

    def message(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        """Compute the message sent from neighbor `x_j` to node `x_i`.

        Called internally by `MessagePassing.propagate`.

        Args:
            x_i (torch.Tensor): Features of the target node, shape `(num_edges, ninp)`.
            x_j (torch.Tensor): Features of the source (neighbor) node, shape `(num_edges, ninp)`.

        Returns:
            torch.Tensor: Message for each edge, shape `(num_edges, nhid)`.
        """
        message = self.message_net_1(torch.cat((x_i, x_j), dim=-1))
        message = self.message_net_2(message)
        return message

    def update(self, message: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Combine a node's aggregated message with its own features.

        Called internally by `MessagePassing.propagate`.

        Args:
            message (torch.Tensor): Aggregated incoming message, shape `(num_nodes, nhid)`.
            x (torch.Tensor): The node's own features, shape `(num_nodes, ninp)`.

        Returns:
            torch.Tensor: Updated node features, shape `(num_nodes, nhid)`.
        """
        update = self.update_net_1(torch.cat((x, message), dim=-1))
        update = self.update_net_2(update)
        return update


class MPMC_net(nn.Module):
    """Graph neural network that transforms random points into a
    low-discrepancy point set by minimizing a discrepancy-based loss.

    Encodes `nbatch` independent batches of `nsamples` random points in
    `dim` dimensions, passes them through `nlayers` `MPNN_layer`s connected
    by a radius graph, decodes back to `dim` dimensions, and squashes to
    `[0,1]^dim` via a sigmoid. Trained (elsewhere, e.g. `MPMC._train`) to
    minimize `loss_fn` evaluated on the resulting points.
    """

    def __init__(self, dim, nhid, nlayers, nsamples, nbatch, radius, loss_fn, weights) -> None:
        super(MPMC_net, self).__init__()
        self.enc = nn.Linear(dim,nhid)
        self.convs = nn.ModuleList()
        for _ in range(nlayers):
            self.convs.append(MPNN_layer(nhid,nhid))
        self.dec = nn.Linear(nhid,dim)
        self.nlayers = nlayers
        self.mse = torch.nn.MSELoss()
        self.nbatch = nbatch
        self.nsamples = nsamples
        self.dim = dim

        self.torch_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        ## random input points for transformation:
        self.x = torch.rand(nsamples * nbatch, dim).to(self.torch_device)

        self.weights = weights

        batch = torch.arange(nbatch).unsqueeze(-1).to(self.torch_device)
        batch = batch.repeat(1, nsamples).flatten()
        self.batch = batch
        self.edge_index = radius_graph(self.x, r=radius, loop=True, batch=batch).to(self.torch_device)

        all_losses = {'L2star', 'L2ctr', 'L2ext', 'L2per', 'L2sym', 'L2mix', 'L2star_weighted',
                      'L2ctr_weighted', 'L2ext_weighted', 'L2per_weighted', 'L2sym_weighted', 'L2mix_weighted'}
        if loss_fn in all_losses:
            self.loss_fn = globals()[loss_fn]
        else:
            raise ValueError(f"Loss function DNE: {loss_fn}")

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Transform the stored random points and compute the discrepancy loss.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: `(loss, X)` where `loss` is
                the scalar mean discrepancy loss (weighted by `self.weights`
                if given) and `X` is the transformed point set, shape
                `(nbatch, nsamples, dim)`.
        """
        X = self.x
        edge_index = self.edge_index

        X = self.enc(X)
        for i in range(self.nlayers):
            X = self.convs[i](X,edge_index,self.batch)
        X = torch.sigmoid(self.dec(X))  ## clamping with sigmoid needed so that warnock's formula is well-defined
        X = X.view(self.nbatch, self.nsamples, self.dim)
        if self.weights is None:
            loss = torch.mean(self.loss_fn(X))
        else:
            loss = torch.mean(self.loss_fn(X, self.weights))
        return loss, X

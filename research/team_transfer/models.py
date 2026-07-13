from __future__ import annotations

import torch
from torch import nn

from .benchmark import CAPABILITY_DIM, MAX_AGENTS, MAX_TASKS, TASK_TYPES


TASK_DIM = CAPABILITY_DIM + TASK_TYPES + 1


class PairScorer(nn.Module):
    def __init__(self, hidden: int, context_dim: int = 0, id_embedding: bool = False):
        super().__init__()
        self.id_embedding = nn.Embedding(MAX_AGENTS, 8) if id_embedding else None
        input_dim = CAPABILITY_DIM + TASK_DIM + context_dim + (8 if id_embedding else 0)
        self.pair = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.idle = nn.Sequential(
            nn.Linear(CAPABILITY_DIM + context_dim + (8 if id_embedding else 0), hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def _context(
        self,
        agents: torch.Tensor,
        tasks: torch.Tensor,
        agent_mask: torch.Tensor,
        task_mask: torch.Tensor,
    ) -> torch.Tensor | None:
        return None

    def forward(self, agents, tasks, agent_mask, task_mask):
        batch, n_agents, _ = agents.shape
        n_tasks = tasks.shape[1]
        context = self._context(agents, tasks, agent_mask, task_mask)
        agent_features = agents
        if context is not None:
            agent_features = torch.cat([agent_features, context], dim=-1)
        if self.id_embedding is not None:
            ids = torch.arange(n_agents, device=agents.device)
            id_features = self.id_embedding(ids)[None].expand(batch, -1, -1)
            agent_features = torch.cat([agent_features, id_features], dim=-1)
        pair_agents = agent_features[:, :, None, :].expand(-1, -1, n_tasks, -1)
        pair_tasks = tasks[:, None, :, :].expand(-1, n_agents, -1, -1)
        task_logits = self.pair(torch.cat([pair_agents, pair_tasks], dim=-1)).squeeze(-1)
        task_logits = task_logits.masked_fill(~task_mask[:, None, :], -1e9)
        idle = self.idle(agent_features)
        return torch.cat([task_logits, idle], dim=-1)


class IndependentPairPolicy(PairScorer):
    pass


class FixedIdentityPolicy(PairScorer):
    def __init__(self, hidden: int):
        super().__init__(hidden=hidden, id_embedding=True)


class MeanPoolPolicy(PairScorer):
    def __init__(self, hidden: int):
        super().__init__(hidden=hidden, context_dim=CAPABILITY_DIM + TASK_DIM)

    def _context(self, agents, tasks, agent_mask, task_mask):
        agent_den = agent_mask.sum(dim=1, keepdim=True).clamp_min(1).unsqueeze(-1)
        task_den = task_mask.sum(dim=1, keepdim=True).clamp_min(1).unsqueeze(-1)
        agent_mean = (agents * agent_mask.unsqueeze(-1)).sum(dim=1, keepdim=True) / agent_den
        task_mean = (tasks * task_mask.unsqueeze(-1)).sum(dim=1, keepdim=True) / task_den
        pooled = torch.cat([agent_mean, task_mean], dim=-1)
        return pooled.expand(-1, agents.shape[1], -1)


class CapabilityHypernetworkPolicy(nn.Module):
    """CASH-inspired shared scorer generated from team and capability context."""

    def __init__(self, hidden: int):
        super().__init__()
        self.agent_encoder = nn.Sequential(
            nn.Linear(CAPABILITY_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.task_encoder = nn.Sequential(
            nn.Linear(TASK_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.hypernetwork = nn.Sequential(
            nn.Linear(hidden * 3, hidden * 2),
            nn.ReLU(),
            nn.Linear(hidden * 2, hidden * 2),
        )
        self.task_projection = nn.Linear(hidden, hidden)
        self.idle = nn.Linear(hidden, 1)
        self.scale = hidden**-0.5

    def forward(self, agents, tasks, agent_mask, task_mask):
        agent_tokens = self.agent_encoder(agents)
        task_tokens = self.task_encoder(tasks)
        agent_den = agent_mask.sum(dim=1, keepdim=True).clamp_min(1).unsqueeze(-1)
        task_den = task_mask.sum(dim=1, keepdim=True).clamp_min(1).unsqueeze(-1)
        team_context = (agent_tokens * agent_mask.unsqueeze(-1)).sum(dim=1, keepdim=True) / agent_den
        task_context = (task_tokens * task_mask.unsqueeze(-1)).sum(dim=1, keepdim=True) / task_den
        context = torch.cat(
            [
                agent_tokens,
                team_context.expand(-1, agents.shape[1], -1),
                task_context.expand(-1, agents.shape[1], -1),
            ],
            dim=-1,
        )
        scale, shift = self.hypernetwork(context).chunk(2, dim=-1)
        generated_agents = agent_tokens * (1.0 + torch.tanh(scale)) + shift
        task_repr = self.task_projection(task_tokens)
        logits = torch.einsum("bnh,bmh->bnm", generated_agents, task_repr) * self.scale
        logits = logits.masked_fill(~task_mask[:, None, :], -1e9)
        return torch.cat([logits, self.idle(generated_agents)], dim=-1)


class PrimitiveSetPolicy(nn.Module):
    def __init__(self, hidden: int, heads: int = 4, primitives: int = 4):
        super().__init__()
        self.agent_encoder = nn.Sequential(nn.Linear(CAPABILITY_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.task_encoder = nn.Sequential(nn.Linear(TASK_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.type_embedding = nn.Parameter(torch.randn(2, hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=hidden * 2,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.primitive_queries = nn.Parameter(torch.randn(primitives, hidden) * 0.05)
        self.primitive_attention = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.agent_projection = nn.Linear(hidden * 2, hidden)
        self.task_projection = nn.Linear(hidden * 2, hidden)
        self.idle = nn.Linear(hidden * 2, 1)
        self.scale = hidden**-0.5

    def forward(self, agents, tasks, agent_mask, task_mask):
        agent_tokens = self.agent_encoder(agents) + self.type_embedding[0]
        task_tokens = self.task_encoder(tasks) + self.type_embedding[1]
        tokens = torch.cat([agent_tokens, task_tokens], dim=1)
        valid = torch.cat([agent_mask, task_mask], dim=1)
        encoded = self.set_encoder(tokens, src_key_padding_mask=~valid)
        queries = self.primitive_queries[None].expand(agents.shape[0], -1, -1)
        primitives, _ = self.primitive_attention(
            queries,
            encoded,
            encoded,
            key_padding_mask=~valid,
            need_weights=False,
        )
        primitive_context = primitives.mean(dim=1, keepdim=True)
        agent_encoded = encoded[:, : agents.shape[1]]
        task_encoded = encoded[:, agents.shape[1] :]
        agent_joint = torch.cat([agent_encoded, primitive_context.expand(-1, agent_encoded.shape[1], -1)], dim=-1)
        task_joint = torch.cat([task_encoded, primitive_context.expand(-1, task_encoded.shape[1], -1)], dim=-1)
        agent_repr = self.agent_projection(agent_joint)
        task_repr = self.task_projection(task_joint)
        logits = torch.einsum("bnh,bmh->bnm", agent_repr, task_repr) * self.scale
        logits = logits.masked_fill(~task_mask[:, None, :], -1e9)
        idle = self.idle(agent_joint)
        return torch.cat([logits, idle], dim=-1)


class TransportSetPolicy(nn.Module):
    """Set encoder with an internal soft one-to-one transport bottleneck."""

    def __init__(self, hidden: int, heads: int = 4, sinkhorn_steps: int = 8):
        super().__init__()
        self.agent_encoder = nn.Sequential(
            nn.Linear(CAPABILITY_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.task_encoder = nn.Sequential(
            nn.Linear(TASK_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.type_embedding = nn.Parameter(torch.randn(2, hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=hidden * 2,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.agent_projection = nn.Linear(hidden, hidden)
        self.task_projection = nn.Linear(hidden, hidden)
        self.idle = nn.Linear(hidden, 1)
        self.scale = hidden**-0.5
        self.sinkhorn_steps = sinkhorn_steps

    def _transport_logits(
        self,
        pair_logits: torch.Tensor,
        idle_logits: torch.Tensor,
        agent_mask: torch.Tensor,
        task_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, n_agents_max, n_tasks_max = pair_logits.shape
        columns = torch.arange(n_agents_max, device=pair_logits.device)
        n_agents = agent_mask.sum(dim=1)
        n_tasks = task_mask.sum(dim=1)
        valid_columns = columns[None, :] < n_agents[:, None]
        task_columns = columns[None, :] < n_tasks[:, None]
        idle_columns = valid_columns & ~task_columns
        valid_matrix = agent_mask[:, :, None] & valid_columns[:, None, :]

        negative = torch.finfo(pair_logits.dtype).min
        transport = pair_logits.new_full(
            (batch, n_agents_max, n_agents_max),
            negative,
        )
        transport[:, :, :n_tasks_max] = torch.where(
            task_mask[:, None, :],
            pair_logits,
            negative,
        )
        transport = torch.where(
            idle_columns[:, None, :],
            idle_logits[:, :, None],
            transport,
        )
        log_plan = torch.where(valid_matrix, transport, negative)

        for _ in range(self.sinkhorn_steps):
            row_normalized = log_plan - torch.logsumexp(
                log_plan,
                dim=2,
                keepdim=True,
            )
            log_plan = torch.where(valid_matrix, row_normalized, negative)
            column_normalized = log_plan - torch.logsumexp(
                log_plan,
                dim=1,
                keepdim=True,
            )
            log_plan = torch.where(valid_matrix, column_normalized, negative)

        task_output = log_plan[:, :, :n_tasks_max]
        idle_output = torch.logsumexp(
            torch.where(
                idle_columns[:, None, :],
                log_plan,
                negative,
            ),
            dim=2,
            keepdim=True,
        )
        idle_output = torch.where(
            (n_agents > n_tasks)[:, None, None],
            idle_output,
            negative,
        )
        return torch.cat([task_output, idle_output], dim=-1)

    def forward(self, agents, tasks, agent_mask, task_mask):
        tokens = torch.cat(
            [
                self.agent_encoder(agents) + self.type_embedding[0],
                self.task_encoder(tasks) + self.type_embedding[1],
            ],
            dim=1,
        )
        valid = torch.cat([agent_mask, task_mask], dim=1)
        encoded = self.encoder(tokens, src_key_padding_mask=~valid)
        agent_repr = self.agent_projection(encoded[:, : agents.shape[1]])
        task_repr = self.task_projection(encoded[:, agents.shape[1] :])
        pair_logits = torch.einsum("bnh,bmh->bnm", agent_repr, task_repr) * self.scale
        idle_logits = self.idle(encoded[:, : agents.shape[1]]).squeeze(-1)
        return self._transport_logits(
            pair_logits,
            idle_logits,
            agent_mask,
            task_mask,
        )


class SetTransformerPolicy(nn.Module):
    def __init__(self, hidden: int, heads: int = 4):
        super().__init__()
        self.agent_encoder = nn.Sequential(nn.Linear(CAPABILITY_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.task_encoder = nn.Sequential(nn.Linear(TASK_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.type_embedding = nn.Parameter(torch.randn(2, hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=hidden * 2,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.agent_projection = nn.Linear(hidden, hidden)
        self.task_projection = nn.Linear(hidden, hidden)
        self.idle = nn.Linear(hidden, 1)
        self.scale = hidden**-0.5

    def forward(self, agents, tasks, agent_mask, task_mask):
        tokens = torch.cat(
            [
                self.agent_encoder(agents) + self.type_embedding[0],
                self.task_encoder(tasks) + self.type_embedding[1],
            ],
            dim=1,
        )
        valid = torch.cat([agent_mask, task_mask], dim=1)
        encoded = self.encoder(tokens, src_key_padding_mask=~valid)
        agent_repr = self.agent_projection(encoded[:, : agents.shape[1]])
        task_repr = self.task_projection(encoded[:, agents.shape[1] :])
        logits = torch.einsum("bnh,bmh->bnm", agent_repr, task_repr) * self.scale
        logits = logits.masked_fill(~task_mask[:, None, :], -1e9)
        idle = self.idle(encoded[:, : agents.shape[1]])
        return torch.cat([logits, idle], dim=-1)


class NoCapabilityPrimitivePolicy(PrimitiveSetPolicy):
    def forward(self, agents, tasks, agent_mask, task_mask):
        return super().forward(torch.zeros_like(agents), tasks, agent_mask, task_mask)


def build_model(name: str, hidden: int) -> nn.Module:
    if name == "independent":
        return IndependentPairPolicy(hidden)
    if name == "fixed_id":
        return FixedIdentityPolicy(hidden)
    if name == "mean_pool":
        return MeanPoolPolicy(hidden)
    if name == "capability_hypernet":
        return CapabilityHypernetworkPolicy(hidden)
    if name == "set_transformer":
        return SetTransformerPolicy(hidden)
    if name == "set_transformer_capacity":
        return SetTransformerPolicy(hidden)
    if name == "primitive_set":
        return PrimitiveSetPolicy(hidden)
    if name == "pma_2":
        return PrimitiveSetPolicy(hidden, primitives=2)
    if name == "pma_4":
        return PrimitiveSetPolicy(hidden, primitives=4)
    if name == "pma_8":
        return PrimitiveSetPolicy(hidden, primitives=8)
    if name == "transport_set":
        return TransportSetPolicy(hidden)
    if name == "primitive_no_capability":
        return NoCapabilityPrimitivePolicy(hidden)
    raise ValueError(f"unknown model: {name}")

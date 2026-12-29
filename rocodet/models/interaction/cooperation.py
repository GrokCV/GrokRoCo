"""RQC cooperation using RCQI detail-first interaction and receiver-local SPM."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from rocodet.variants import ABLATIONS, COMPONENTS

from .query_centers import ObjectQueryCenters
from .reliability import TypeMagnitudeReliability
from .scene_prior import ScenePriorMining, distribution_target, mlp

SIDES = ("rgb", "rdm")


class ReliabilityGuidedCooperation(nn.Module):
    def __init__(self, classes, config):
        super().__init__()
        self.classes = classes
        self.aux_weight = config["auxiliary_weight"]
        self.type_weight = config["type_loss_weight"]
        self.level_weight = config["level_loss_weight"]
        bins = config["position_area"]
        cells = bins["position_bins"] * bins["area_bins"]
        self.spm = nn.ModuleDict({s: ScenePriorMining(classes, cells) for s in SIDES})
        self.oqc = nn.ModuleDict({s: ObjectQueryCenters() for s in SIDES})
        self.tmr = nn.ModuleDict({s: TypeMagnitudeReliability() for s in SIDES})
        self.own_norm = nn.LayerNorm(256)
        self.donor_norm = nn.LayerNorm(256)
        for name in (
            "q_summary",
            "k_summary",
            "v_summary",
            "summary_guide",
            "q_detail",
            "k_detail",
            "v_detail",
        ):
            setattr(self, name, nn.Linear(256, 256, bias=False))
        self.beta = mlp(768, 256, 128)
        self.gamma = mlp(512, 1, 128)
        self.out_proj = nn.Linear(256, 256)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.count_encoder = mlp(classes, 256)
        self.position_area_encoder = mlp(classes * cells, 256)
        self.local_area_gate = nn.Linear(512, 1)
        nn.init.zeros_(self.local_area_gate.weight)
        nn.init.constant_(self.local_area_gate.bias, math.log(0.2 / 0.8))
        for side in SIDES:
            self.register_buffer(
                "position_edges_" + side,
                torch.tensor(bins["position_edges"][side], dtype=torch.float32),
            )
            self.register_buffer(
                "area_edges_" + side, torch.tensor(bins["area_edges"][side], dtype=torch.float32)
            )

        # Build first so a switch does not change the initialization of surviving layers.
        components = ABLATIONS[config["ablation"]] if "ablation" in config else COMPONENTS
        self.use_rcqi = "rcqi" in components
        if "spm" not in components:
            self.spm = None
            for side in SIDES:
                delattr(self, "position_edges_" + side)
                delattr(self, "area_edges_" + side)
        if "oqc" not in components:
            self.oqc = None
        if "tmr" not in components:
            self.tmr = None
        if not self.use_rcqi or self.spm is None:
            self.count_encoder = self.position_area_encoder = self.local_area_gate = None
        if not self.use_rcqi:
            for name in (
                "own_norm",
                "donor_norm",
                "q_summary",
                "k_summary",
                "v_summary",
                "summary_guide",
                "q_detail",
                "k_detail",
                "v_detail",
                "beta",
                "gamma",
                "out_proj",
            ):
                delattr(self, name)

    def forward(self, queries, logits, features, targets=None):
        statistics, centers, reliability = {}, {}, {}
        for side in SIDES:
            confidence = logits[side].float().sigmoid().amax(-1).detach()
            if self.spm is not None:
                statistics[side] = self.spm[side](queries[side].float(), confidence)
            if self.use_rcqi and self.oqc is not None:
                valid = queries[side].new_ones(queries[side].shape[0])
                centers[side] = self.oqc[side](queries[side].detach(), confidence, valid)
            if self.tmr is not None:
                reliability[side] = self.tmr[side](features[side])
        losses = self.auxiliary_losses(statistics, reliability, targets)
        if not self.use_rcqi:
            return queries, losses

        updated = {}
        for receiver, donor in (("rgb", "rdm"), ("rdm", "rgb")):
            query = queries[receiver].float()
            own = self.own_norm(query)
            donor_queries = self.donor_norm(queries[donor].detach().float())
            attention = (
                self.q_detail(own) @ self.k_detail(donor_queries).transpose(1, 2) / 16.0
            ).softmax(-1)
            detail = attention @ self.v_detail(donor_queries)
            roles, priors = [], []
            if centers:
                center, mass = centers[donor]
                roles.append(center)
                priors.append(mass.clamp_min(1e-8).log())
            if statistics:
                count = self.count_encoder(statistics[donor]["counts"].detach().log1p())
                roles.append(count[:, None])
                priors.append(count.new_full((len(count), 1), -math.log(2)))
            summary = torch.zeros_like(own)
            if roles:
                slots = torch.cat(roles, 1)
                guided = own + 0.1 * self.summary_guide(detail)
                scores = self.q_summary(guided) @ self.k_summary(slots).transpose(1, 2) / 16.0
                weights = (scores + torch.cat(priors, 1)[:, None]).softmax(-1)
                summary = weights @ self.v_summary(slots)
            gamma = self.gamma(torch.cat([own, summary], -1)).sigmoid()
            beta = self.beta(torch.cat([own, summary, detail], -1)).sigmoid()
            cross_delta = self.out_proj(beta * (summary + gamma * detail))
            if reliability:
                cross_delta = cross_delta * reliability[donor]["quality"].detach()[:, None, None]
            local_delta = torch.zeros_like(query)
            if statistics:
                area = self.position_area_encoder(statistics[receiver]["scale"].detach().flatten(1))
                own_area = self.v_summary(area)[:, None].expand_as(own)
                local_gate = self.local_area_gate(torch.cat([own, own_area], -1)).sigmoid()
                local_delta = F.linear(local_gate * own_area, self.out_proj.weight, bias=None)
            updated[receiver] = (query + 0.1 * (cross_delta + local_delta)).to(
                queries[receiver].dtype
            )
        return updated, losses

    def auxiliary_losses(self, statistics, reliability, targets):
        if targets is None:
            return {}
        losses = {}
        for side in statistics:
            counts, distributions = [], []
            for index, target in enumerate(targets[side]):
                if not target.get("valid", True):
                    continue
                labels, boxes = target["labels"], target["boxes"]
                truth = torch.bincount(labels, minlength=self.classes).to(
                    statistics[side]["counts"]
                )
                counts.append(
                    F.smooth_l1_loss(statistics[side]["counts"][index].log1p(), truth.log1p())
                )
                for category in range(self.classes):
                    selected = labels == category
                    if selected.any():
                        histogram = distribution_target(
                            boxes[selected],
                            getattr(self, "position_edges_" + side),
                            getattr(self, "area_edges_" + side)[category],
                        )
                        distributions.append(
                            -(
                                histogram
                                * statistics[side]["scale_logits"][index, category].log_softmax(-1)
                            ).sum()
                        )
            zero = statistics[side]["counts"].sum() * 0.0
            losses[side + "/count"] = (
                0.5 * self.aux_weight * (torch.stack(counts).mean() if counts else zero)
            )
            losses[side + "/position_area"] = (
                0.5
                * self.aux_weight
                * (torch.stack(distributions).mean() if distributions else zero)
            )
        for side in reliability:
            device = reliability[side]["type_logits"].device
            types = torch.tensor([t["type"] for t in targets[side]], device=device)
            levels = torch.tensor([t["level"] for t in targets[side]], device=device)
            losses[side + "/quality_type"] = (
                0.5 * self.type_weight * F.cross_entropy(reliability[side]["type_logits"], types)
            )
            losses[side + "/quality_level"] = (
                0.5 * self.level_weight * F.cross_entropy(reliability[side]["level_logits"], levels)
            )
        return losses

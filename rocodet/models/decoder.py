"""Pause the official v2 decoder after layer one, preserving its loss outputs."""

import importlib

import torch


def inverse_sigmoid(value):
    value = value.clamp(0, 1)
    return (value.clamp_min(1e-5) / (1 - value).clamp_min(1e-5)).log()


class NativeDecode:
    def __init__(self, decoder, features, targets=None, include_denoising=True):
        self.module = decoder
        if decoder.num_layers < 2 or decoder.decoder.eval_idx < 1:
            raise ValueError("The message interface requires at least two evaluated layers")
        self.memory, self.shapes = decoder._get_encoder_input(features)
        self.dn_meta, self.mask = None, None
        dn_content = dn_reference = None
        if include_denoising and decoder.training and decoder.num_denoising:
            if targets is None:
                raise ValueError("Training with denoising requires native targets")
            helpers = importlib.import_module(type(decoder).__module__)
            dn_content, dn_reference, self.mask, self.dn_meta = (
                helpers.get_contrastive_denoising_training_group(
                    targets,
                    decoder.num_classes,
                    decoder.num_queries,
                    decoder.denoising_class_embed,
                    num_denoising=decoder.num_denoising,
                    label_noise_ratio=decoder.label_noise_ratio,
                    box_noise_scale=decoder.box_noise_scale,
                )
            )
        self.content, references, self.encoder_boxes, self.encoder_logits = (
            decoder._get_decoder_input(self.memory, self.shapes, dn_content, dn_reference)
        )
        self.reference = references.sigmoid()
        self.boxes, self.logits = [], []
        self._step(0)

    def _step(self, index):
        host = self.module
        reference = self.reference.detach()
        position = host.query_pos_head(reference)
        self.content = host.decoder.layers[index](
            self.content,
            reference.unsqueeze(2),
            self.memory,
            self.shapes,
            attn_mask=self.mask,
            query_pos_embed=position,
        )
        delta = host.dec_bbox_head[index](self.content)
        next_reference = (delta + inverse_sigmoid(reference)).sigmoid()
        # v2's auxiliary box path retains the previous refinement's gradient.
        box = next_reference if index == 0 else (delta + inverse_sigmoid(self.reference)).sigmoid()
        self.boxes.append(box)
        self.logits.append(host.dec_score_head[index](self.content))
        self.reference = next_reference

    @property
    def tokens(self):
        return self.content[:, -self.module.num_queries :]

    @property
    def scores(self):
        return self.logits[0][:, -self.module.num_queries :]

    def finish(self, tokens):
        if tokens.shape != self.tokens.shape:
            raise ValueError("Fusion must preserve the normal-query shape")
        count = self.module.num_queries
        self.content = torch.cat((self.content[:, :-count], tokens), 1)
        end = self.module.num_layers if self.module.training else self.module.decoder.eval_idx + 1
        for index in range(1, end):
            self._step(index)
        boxes, logits = torch.stack(self.boxes), torch.stack(self.logits)
        dn_boxes = dn_logits = None
        if self.dn_meta is not None:
            dn_boxes, boxes = boxes.split(self.dn_meta["dn_num_split"], dim=2)
            dn_logits, logits = logits.split(self.dn_meta["dn_num_split"], dim=2)
        output = {"pred_logits": logits[-1], "pred_boxes": boxes[-1]}
        if self.module.training and self.module.aux_loss:

            def pairs(scores, coordinates):
                return [
                    {"pred_logits": score, "pred_boxes": box}
                    for score, box in zip(scores, coordinates)
                ]

            output["aux_outputs"] = pairs(logits[:-1], boxes[:-1])
            output["enc_aux_outputs"] = pairs(self.encoder_logits, self.encoder_boxes)
            output["enc_meta"] = {"class_agnostic": self.module.query_select_method == "agnostic"}
            if self.dn_meta is not None:
                output["dn_aux_outputs"] = pairs(dn_logits, dn_boxes)
                output["dn_meta"] = self.dn_meta
        return output

import torch
from torch import nn
import torch.nn.functional as F


class Combiner(nn.Module):
    """
    Combiner module which once trained fuses textual and visual information
    """

    def __init__(self, clip_feature_dim: int, projection_dim: int, hidden_dim: int,
                 patch_pooling: str = "mean"):
        """
        :param clip_feature_dim: CLIP input feature dimension
        :param projection_dim: projection dimension
        :param hidden_dim: hidden dimension
        :param patch_pooling: how to pool reference image patches
        """
        super(Combiner, self).__init__()

        self.text_projection_layer = nn.Linear(clip_feature_dim, projection_dim)
        self.image_projection_layer = nn.Linear(clip_feature_dim, projection_dim)

        self.dropout1 = nn.Dropout(0.5)
        self.dropout2 = nn.Dropout(0.5)
        self.dropout3 = nn.Dropout(0.5)

        self.combiner_layer = nn.Linear(projection_dim * 2, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, clip_feature_dim)


        self.dynamic_scalar = nn.Sequential(nn.Linear(projection_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(0.5),
                                            nn.Linear(hidden_dim, 1), nn.Sigmoid())

        self.logit_scale = 100
        if patch_pooling not in ("mean", "max", "text_attention"):
            raise ValueError(f"Unknown patch pooling mode: {patch_pooling}")
        self.patch_pooling = patch_pooling
        if patch_pooling == "text_attention":
            attention_hidden = max(64, clip_feature_dim // 4)
            self.text_attention_pooler = nn.Sequential(
                nn.Linear(clip_feature_dim * 2, attention_hidden),
                nn.Tanh(),
                nn.Linear(attention_hidden, 1),
            )
            nn.init.zeros_(self.text_attention_pooler[-1].weight)
            nn.init.zeros_(self.text_attention_pooler[-1].bias)
        self.patch_projector: nn.Module | None = None
        self._patch_in_dim: int | None = None

    def forward(self, image_features: torch.tensor, text_features: torch.tensor,
                target_features: torch.tensor) -> torch.tensor:
        """
        Takes as input a triplet: image_features, text_features and target_features and outputs the logits which are
        the normalized dot product between the predicted features and the target_features.
        The logits are also multiplied by logit_scale parameter
        :param image_features: CLIP reference image features
        :param text_features: CLIP relative caption features
        :param target_features: CLIP target image features
        :return: scaled logits
        """
        predicted_features = self.combine_features(image_features, text_features)
        target_features = F.normalize(target_features, dim=-1)

        logits = self.logit_scale * predicted_features @ target_features.T
        return logits

    def combine_features(self, image_features: torch.tensor, text_features: torch.tensor) -> torch.tensor:
        """
        Combine the reference image features and the caption features. It outputs the predicted features
        :param image_features: CLIP reference image features
        :param text_features: CLIP caption features
        :return: predicted features
        """
        text_projected_features = self.dropout1(F.relu(self.text_projection_layer(text_features)))

        if image_features.dim() == 3:
            patch_dim = image_features.shape[-1]
            if patch_dim != self.image_projection_layer.in_features:
                self._ensure_patch_projector(patch_dim)
                image_features = self.patch_projector(image_features)

            if self.patch_pooling == "max":
                image_for_blend = image_features.max(dim=1).values
            elif self.patch_pooling == "text_attention":
                patch_features = F.normalize(image_features, dim=-1)
                caption_features = F.normalize(text_features, dim=-1)
                caption_features = caption_features.unsqueeze(1).expand_as(patch_features)
                scores = self.text_attention_pooler(
                    torch.cat((patch_features, caption_features), dim=-1)).squeeze(-1)
                weights = torch.softmax(scores.float(), dim=1).to(image_features.dtype)
                image_for_blend = (weights.unsqueeze(-1) * image_features).sum(dim=1)
            else:
                image_for_blend = image_features.mean(dim=1)
        else:
            image_for_blend = image_features
        image_projected_features = self.dropout2(F.relu(self.image_projection_layer(image_for_blend)))

        raw_combined_features = torch.cat((text_projected_features, image_projected_features), -1)
        combined_features = self.dropout3(F.relu(self.combiner_layer(raw_combined_features)))
        dynamic_scalar = self.dynamic_scalar(raw_combined_features)
        output = self.output_layer(combined_features) + dynamic_scalar * text_features + (
            1 - dynamic_scalar) * image_for_blend
        return F.normalize(output, dim=-1)

    def _ensure_patch_projector(self, in_dim: int):
        """Ensure there is a linear layer projecting patch features of dimension `in_dim` to
        the CLIP feature dimension used by this Combiner. If the projector already exists for
        this input dimension it is a no-op. The created layer is registered as a submodule so
        that it will be tracked by `model.parameters()` and optimized normally.
        """
        if self.patch_projector is not None and self._patch_in_dim == in_dim:
            return

        self.patch_projector = nn.Linear(in_dim, self.image_projection_layer.in_features)
        dev = next(self.image_projection_layer.parameters()).device
        self.patch_projector.to(dev)
        self._patch_in_dim = in_dim
        print(f"[Combiner] created patch_projector {in_dim}->{self.image_projection_layer.in_features} on {dev}")

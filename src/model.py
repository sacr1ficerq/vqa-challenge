import torch
import torch.nn as nn
from torchvision import models
from transformers import DistilBertModel


class VQABaseline(nn.Module):
    def __init__(self,
                 num_classes,
                 model_name="distilbert-base-uncased",
                 text_features=512,
                 image_features=768,
                 cls_hidden=512,
                 dropout=0.3):
        super().__init__()
        self.resnet = models.resnet18(pretrained=True)
        self.resnet.fc = nn.Identity()  # remove last layer (old classifier)

        self.bert = DistilBertModel.from_pretrained(model_name)  # (768 features)

        self.classifier = nn.Sequential(
            nn.Linear(text_features + image_features, cls_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(cls_hidden, num_classes),
        )

    def forward(self, images, input_ids, attention_mask):
        img_feats = self.resnet(images)  # [B, T]

        txt_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        txt_feats = txt_out.last_hidden_state[:, 0, :]  # CLS: [B, I]

        combined = torch.cat((img_feats, txt_feats), dim=1)  # [B, T+I]
        logits = self.classifier(combined)

        return logits


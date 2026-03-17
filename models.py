import torch
import torch.nn as nn
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor, WavLMModel, WavLMConfig, AutoModel

class BiLSTM(nn.Module):

    def __init__(self, num_layers, in_dims, hidden_dims, out_dims):
        super().__init__()

        self.lstm = nn.LSTM(in_dims, hidden_dims, num_layers, bidirectional=True)
        self.proj = nn.Linear(hidden_dims * 2, out_dims)

    def forward(self, feat):
        hidden, _ = self.lstm(feat)
        output = self.proj(hidden)
        return output

class Wav2Vec2CTC(nn.Module):

    def __init__(self, out_dims, layer=12, freeze_layers=0, weighted_layers=False, complex_head=False):
        super().__init__()
        self.model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        self.model.freeze_feature_encoder()
        self.layer = layer
        self.weighted_layers = weighted_layers
        # self.proj = nn.Linear(768, out_dims)
        
        if complex_head:
            self.proj = nn.Sequential(
                nn.Linear(768, 512),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(512, out_dims)
            )
        else:
            self.proj = nn.Linear(768, out_dims)

        if weighted_layers:
            self.layer_weights = nn.Parameter(torch.ones(12) / 12)
        
        for i in range(freeze_layers):
            for param in self.model.encoder.layers[i].parameters():
                param.requires_grad = False

    def forward(self, feat):
        outputs = self.model(feat, output_hidden_states=True)
        if self.weighted_layers:
            hidden_states = torch.stack(outputs.hidden_states[1:], dim=0)
            weights = torch.softmax(self.layer_weights, dim=0)
            hidden = (weights.view(-1, 1, 1, 1) * hidden_states).sum(dim=0)
        else:
            hidden = outputs.hidden_states[self.layer]
        output = self.proj(hidden)
        return output

class WavLMCTC(nn.Module):

    def __init__(self, out_dims, layer=12, freeze_layers=0, weighted_layers=False, complex_head=False):
        super().__init__()
        config = WavLMConfig.from_pretrained("microsoft/wavlm-base")
        config.mask_time_prob = 0.075
        config.mask_feature_prob = 0.008
        self.model = WavLMModel.from_pretrained("microsoft/wavlm-base",config=config)
        self.model.freeze_feature_encoder()
        self.layer = layer
        self.weighted_layers = weighted_layers
        
        if complex_head:
            self.proj = nn.Sequential(
                nn.Linear(768, 512),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(512, out_dims)
            )
        else:
            self.proj = nn.Linear(768, out_dims)

        if weighted_layers:
            self.layer_weights = nn.Parameter(torch.ones(12) / 12)
        
        for i in range(freeze_layers):
            for param in self.model.encoder.layers[i].parameters():
                param.requires_grad = False

    def forward(self, feat):
        outputs = self.model(feat, output_hidden_states=True)
        if self.weighted_layers:
            hidden_states = torch.stack(outputs.hidden_states[1:], dim=0)
            weights = torch.softmax(self.layer_weights, dim=0)
            hidden = (weights.view(-1, 1, 1, 1) * hidden_states).sum(dim=0)
        else:
            hidden = outputs.hidden_states[self.layer]
        output = self.proj(hidden)
        return output
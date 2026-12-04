import torch
from torch import nn

class LiveWeatherRainfallTransformer(nn.Module):
    """
    Encoder: past observed rainfall + archived weather-forecast covariates.
    Decoder: future weather-forecast covariates for each forecast day.
    Outputs: rainfall occurrence logits and conditional log-amounts.
    """
    def __init__(self,n_stations,history_features=11,future_features=11,
                 history_len=30,horizon=7,d_model=48,n_heads=4,n_layers=2,dropout=.10):
        super().__init__()
        self.history_projection=nn.Linear(history_features,d_model)
        self.future_projection=nn.Linear(future_features,d_model)
        self.station_embedding=nn.Embedding(n_stations,d_model)
        self.history_position=nn.Parameter(torch.zeros(1,history_len,d_model))
        self.future_position=nn.Parameter(torch.zeros(1,horizon,d_model))
        enc=nn.TransformerEncoderLayer(d_model,n_heads,d_model*2,dropout,
                                       batch_first=True,norm_first=True,activation="gelu")
        self.encoder=nn.TransformerEncoder(enc,num_layers=n_layers)
        dec=nn.TransformerDecoderLayer(d_model,n_heads,d_model*2,dropout,
                                       batch_first=True,norm_first=True,activation="gelu")
        self.decoder=nn.TransformerDecoder(dec,num_layers=n_layers)
        self.norm=nn.LayerNorm(d_model)
        self.occurrence_head=nn.Linear(d_model,1)
        self.amount_head=nn.Sequential(nn.Linear(d_model,24),nn.GELU(),nn.Linear(24,1))
        nn.init.normal_(self.history_position,std=.02)
        nn.init.normal_(self.future_position,std=.02)

    def forward(self,history,future,station_ids):
        emb=self.station_embedding(station_ids).unsqueeze(1)
        memory=self.encoder(self.history_projection(history)+emb+self.history_position)
        query=self.future_projection(future)+emb+self.future_position
        decoded=self.norm(self.decoder(query,memory))
        return self.occurrence_head(decoded).squeeze(-1),self.amount_head(decoded).squeeze(-1)

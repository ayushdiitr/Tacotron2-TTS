from dataclasses import dataclass

from torch import nn
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


@dataclass
class Tacotron2Config:

    ### Mel Input Features ###
    num_mels: int = 80 

    ### Character Embeddings ###
    character_embed_dim: int = 512
    num_chars: int = 67
    pad_token: int = 0

    ### Encoder config ###
    encoder_kernel_size: int = 5
    encoder_n_convolutions: int = 3
    encoder_embed_dim: int = 512
    encoder_dropout_p: float = 0.5
    
    ### Decoder Config ###
    decoder_embed_dim: int = 1024
    decoder_prenet_dim: int = 256
    decoder_prenet_depth: int = 2
    decoder_prenet_dropout_p: float = 0.5
    decoder_postnet_num_convs: int = 5
    decoder_postnet_n_filters: int = 512
    decoder_postnet_kernel_size: int = 5
    decoder_postnet_dropout_p: float = 0.5
    decoder_dropout_p: float = 0.1

    ### Attention Config ###
    attention_dim: int = 128
    attention_location_n_filters: int = 32
    attention_location_kernel_size: int = 31
    attention_dropout_p: float = 0.1

class LinearNorm(nn.Module):
    def __init__(self, in_features, out_featurses, bias=True, w_init_grain="linear"):
        super(LinearNorm, self).__init__()

        self.linear = nn.Linear(in_features, out_featurses, bias=bias)

        torch.nn.init.xavier_uniform_(self.linear.weight, gain=torch.nn.init.calculate_gain(w_init_grain))
    
    def forward(self, x):
        return self.linear(x)

class ConvNorm(nn.Module):
    """
    Standard Convolutional layer with different intialization strategies
    """
    def __init__(self, 
                 in_channels,
                 out_channels, 
                 kernel_size=1, 
                 stride=1, 
                 padding=None, 
                 dilation=1, 
                 bias=True, 
                 w_init_grain="linear"):
        
        super(ConvNorm, self).__init__()

        if padding is None:
            padding = "same"

        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size=kernel_size, 
            stride=stride, padding=padding, dilation=dilation, 
            bias=bias
        )

        torch.nn.init.xavier_uniform_(
            self.conv.weight, gain=torch.nn.init.calculate_gain(w_init_grain))

    def forward(self, x):
        return self.conv(x)

class Encoder(nn.Module):
    def __init__(self, config: Tacotron2Config):

        super(Encoder, self).__init__()

        self.config = config

        self.embeddings = nn.Embedding(config.num_chars, config.character_embed_dim, padding_idx=config.pad_token)

        self.convolutions = nn.ModuleList()

        for i in range(config.encoder_n_convolutions):
            self.convolutions.append(
                nn.Sequential(
                    ConvNorm(
                        in_channels=config.encoder_embed_dim if i != 0 else config.character_embed_dim,
                        out_channels=config.encoder_embed_dim, 
                        kernel_size=config.encoder_kernel_size,
                        stride=1, 
                        padding="same", 
                        dilation=1, 
                        w_init_grain="relu"
                    ),

                    nn.BatchNorm1d(config.encoder_embed_dim), 
                    nn.ReLU(), 
                    nn.Dropout(config.encoder_dropout_p)
                )
            )

        self.lstm = nn.LSTM(
            input_size=config.encoder_embed_dim,
            hidden_size=config.encoder_embed_dim//2,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

    def forward(self,x, text_inputs=None):
        x = self.embeddings(x).transpose(1,2)

        batch_size, channels, seq_len = x.shape

        if text_inputs is None:
            text_inputs = torch.full((batch_size, ), fill_value=seq_len, device=x.device)

        for block in self.convolutions:
            x = block(x)

        x = x.transpose(1, 2)

        x = pack_padded_sequence(x, text_inputs.cpu(), batch_first=True)

        outputs, _ = self.lstm(x)
        outputs, _ = pad_packed_sequence(outputs, batch_first=True)

        return outputs 
          

class Prenet(nn.Module):
    def __init__(self, input_dim, prenet_dim, prenet_depth, dropout_p=0.5):
        super(Prenet, self).__init__()

        self.dropout_p = dropout_p
        dims = [input_dim] + [prenet_dim for _ in range(prenet_depth)]

        self.layers = nn.ModuleList()
        
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            self.layers.append(nn.Sequential(LinearNorm(in_features=in_dim, out_featurses=out_dim, bias=False, w_init_grain="relu"), nn.ReLU()))

    def forward(self, x):
        for layer in self.layers:
            x = F.dropout(layer(x), p=self.dropout_p, training=True)

            return x 

class LocationLayer(nn.Module):
    def __init__(self, attention_n_filters, attention_kernel_size, attention_dim):
        super(LocationLayer, self).__init__()

        self.conv = ConvNorm(in_channels=2, out_channels=attention_n_filters, kernel_size=attention_kernel_size, padding="same", bias=False)
        self.proj = LinearNorm(attention_n_filters, attention_dim, bias=False, w_init_grain="tanh")

    def forward(self, attention_weights):
        # B  x 2 x S
        attention_weights = self.conv(attention_weights).transpose(1,2)
        attention_weights = self.proj(attention_weights)
        return attention_weights

class LocalSensitiveAttention(nn.Module):
    def __init__(self, attention_dim, decoder_hidden_size, encoder_hidden_size, attention_n_filters, attention_kernel_size):
        super(LocalSensitiveAttention, self).__init__()

        self.in_proj = LinearNorm(decoder_hidden_size, attention_dim, bias=True, w_init_grain="tanh")
        self.enc_proj = LinearNorm(encoder_hidden_size, attention_dim, bias=False, w_init_grain="tanh")

        self.what_have_i_said = LocationLayer(attention_n_filters, attention_kernel_size, attention_dim)

        self.energy_proj = LinearNorm(attention_dim, 1 , bias=False, w_init_grain="tanh")

        self.reset()

    def reset(self):
        self.enc_proj_cache = None
    
    def _calculate_alignment_energies(self, mel_input, encoder_output, cumulative_attention_weights, mask=None):
        
        mel_proj = self.in_proj(mel_input).unsqueeze(1) # B x 1 x 128

        if self.enc_proj_cache is None:
            self.enc_proj_cache = self.enc_proj(encoder_output)

        cumulative_attention_weights = self.what_have_i_said(cumulative_attention_weights)

        energies = torch.tanh(mel_proj + cumulative_attention_weights + self.enc_proj_cache)

        energies = self.energy_proj(energies).squeeze(-1)

        if mask is not None:
            energies = energies.masked_fill_(mask, -float("inf"))

        return energies

    def forward(self, mel_input, encoder_output, cumulative_attention_weights, mask=None):
        energies = self._calculate_alignment_energies(mel_input, encoder_output, cumulative_attention_weights, mask)

        attention_weights = F.softmax(energies, dim=1)

        attention_context = torch.bmm(attention_weights.unsqueeze(1), encoder_output).squeeze(1)
        
        # softmax(QK^T) V
        return attention_context, attention_weights

    
class PostNet(nn.Module):

    """
    To take final generated Mel from LSTM and postprocess to allow for
    any missing details to be added in (learns the residual!)
    """
    def __init__(self, 
                 num_mels, 
                 postnet_num_convs=5, 
                 postnet_n_filters=512, 
                 postnet_kernel_size=5,
                 postnet_dropout_p=0.5):
        
        super(PostNet, self).__init__()

        self.convs = nn.ModuleList()

        self.convs.append(
            nn.Sequential(
                ConvNorm(num_mels, 
                         postnet_n_filters, 
                         kernel_size=postnet_kernel_size, 
                         padding="same",
                         w_init_grain="tanh"), 

                nn.BatchNorm1d(postnet_n_filters),
                nn.Tanh(), 
                nn.Dropout(postnet_dropout_p)
            )
        )

        for _ in range(postnet_num_convs - 2):
            
            self.convs.append(
                nn.Sequential(
                    ConvNorm(postnet_n_filters, 
                             postnet_n_filters, 
                             kernel_size=postnet_kernel_size, 
                             padding="same",
                             w_init_grain="tanh"), 

                    nn.BatchNorm1d(postnet_n_filters),
                    nn.Tanh(), 
                    nn.Dropout(postnet_dropout_p)
                )
            )

        self.convs.append(
            nn.Sequential(
                    ConvNorm(postnet_n_filters, 
                             num_mels, 
                             kernel_size=postnet_kernel_size, 
                             padding="same"), 

                    nn.BatchNorm1d(num_mels),
                    nn.Dropout(postnet_dropout_p)
                )
        )
    
    def forward(self, x):
        
        x = x.transpose(1,2)
        for conv_block in self.convs:
            x = conv_block(x)
        x = x.transpose(1,2)
        return x

class Decoder(nn.Module):
    def __init__(self, config):
        super(Decoder, self).__init__()

        self.config  = config

        self.prenet = Prenet(
            input_dim=self.config.num_mels,
            prenet_dim=self.config.decoder_prenet_dim,
            prenet_depth=self.config.decoder_prenet_depth,
        )

        self.rnn = nn.ModuleList(
            [
                nn.LSTMCell(config.decoder_prenet_dim + config.encoder_embed_dim, config.decoder_embed_dim),
                nn.LSTMCell(config.decoder_embed_dim + config.encoder_embed_dim, config.decoder_embed_dim),
            ]
        )

        self.attention = LocalSensitiveAttention(
            attention_dim=config.attention_dim,
            decoder_hidden_size=config.decoder_embed_dim,
            encoder_hidden_size=config.encoder_embed_dim,
            attention_n_filters=config.attention_location_n_filters,
            attention_kernel_size=config.attention_location_kernel_size
        )

        self.mel_proj = LinearNorm(config.decoder_embed_dim + config.encoder_embed_dim, config.num_mels)
        self.stop_proj = LinearNorm(config.decoder_embed_dim + config.encoder_embed_dim, 1, w_init_grain="sigmoid")
        
        self.postnet = PostNet(
            num_mels=config.num_mels,
            postnet_num_convs=config.decoder_postnet_num_convs,
            postnet_n_filters=config.decoder_postnet_n_filters,
            postnet_kernel_size=config.decoder_postnet_kernel_size,
            postnet_dropout_p=config.decoder_postnet_dropout_p
        )

    def _init_decoder(self, encoder_output, encoder_mask=None):
         
        B, S, E = encoder_output.shape
        device = encoder_output.device
        
        self.h = [torch.zeros(B, self.config.decoder_embed_dim, device=device) for _ in range(2)]
        self.c = [torch.zeros(B, self.config.decoder_embed_dim, device=device) for _ in range(2)]

        self.cumulative_attention_weights = torch.zeros(B, S, device=device)

        self.attn_weight =  torch.zeros(B, S, device=device)

        self.attn_context = torch.zeros(B, self.config.encoder_embed_dim, device=device)

        self.encoder_output = encoder_output
        self.encoder_mask = encoder_mask

    def _bos_frme(self, B):
        start_frame_zeros = torch.zeros(B, 1, self.config.num_mels)
        return start_frame_zeros

    def decode(self, mel_step):
        rnn_input = torch.cat([mel_step, self.attn_context], dim=-1)

        self.h[0], self.c[0] = self.rnn[0](rnn_input, (self.h[0], self.c[0]))

        attn_hidden = F.dropout(self.h[0], self.config.attention_dropout_p, self.training)
        attn_weights_cat = torch.cat(
            [self.attn_weight.unsqueeze(1), self.cumulative_attention_weights.unsqueeze(1)], dim=1
        )

        # this above is 1 step of decoding, TODO: imoplement a for loop for the rest of the decoding steps later
        attention_context, attention_weights = self.attention(attn_hidden, self.encoder_output, attn_weights_cat, mask=self.encoder_mask)
        self.attn_weight = attention_weights
        self.cumulative_attention_weights = self.cumulative_attention_weights + attention_weights

        self.attn_context = attention_context

        decoder_input = torch.cat([attn_hidden , self.attn_context], dim = -1)

        self.h[1], self.c[1] = self.rnn[1](decoder_input, (self.h[1], self.c[1]))
        # self.h[1], self.c[1] = F.dropout(self.rnn[1])

        decoder_hidden = F.dropout(self.h[1], self.config.attention_dropout_p, self.training)

        next_pred_input = torch.cat([decoder_hidden, self.attn_context], dim = -1)

        mel_output = self.mel_proj(next_pred_input)
        stop_out = self.stop_proj(next_pred_input)

        return mel_output, stop_out, attention_weights


    def forward(self, encoder_output, encoder_mask, mels, decoder_mask):
        start_feature_vector = self._bos_frme(mels.shape[0]).to(encoder_output.device)
        mels_w_start = torch.cat([start_feature_vector, mels], dim=1)

        self._init_decoder(encoder_output, encoder_mask)

        mel_outs, stop_tokens, attn_weights = [], [], []

        T_dec = mels.shape[1]

        mel_proj = self.prenet(mels_w_start)

        for i in range(T_dec):

            if i == 0:
                self.attention.reset()

            step_input = mel_proj[:, i, :]

            mel_out , stop_out , attention_weights = self.decode(step_input)

            mel_outs.append(mel_out)
            stop_tokens.append(stop_out)
            attn_weights.append(attention_weights)
        
        mel_outs = torch.stack(mel_outs, dim=1)
        stop_tokens = torch.stack(stop_tokens, dim=1).squeeze()
        attention_weights = torch.stack(attn_weights, dim=1)
        mel_residual = self.postnet(mel_outs)

        ### Mask ###
        decoder_mask = decoder_mask.unsqueeze(-1).bool()
        mel_outs = mel_outs.masked_fill(decoder_mask, 0.0)
        mel_residual = mel_residual.masked_fill(decoder_mask, 0.0)
        attention_weights = attention_weights.masked_fill(decoder_mask, 0.0)
        stop_tokens = stop_tokens.masked_fill(decoder_mask.squeeze(), 1e3)

        return mel_outs, mel_residual, stop_tokens, attention_weights

    @torch.inference_mode()
    def inference(self, encoder_output, max_encode_steps=1000):

        start_feature_vector = self._bos_frme(B=1).squeeze(0)
        self._init_decoder(encoder_output, encoder_mask=None)

        mel_outs, stop_outs, attn_weights = [],[], []

        _input = start_feature_vector
        self.attention.reset()

        while True:
            _input = self.prenet(_input)

            mel_out, stop_out, attention_weight = self.decode(_input)


            mel_outs.append(mel_out)
            stop_outs.append(stop_out)
            attn_weights.append(attention_weight)

            if torch.sigmoid(stop_out) > 0.5:
                break

            elif len(mel_outs) > max_encode_steps:
                print("Max decode steps reached, stopping inference")
                break

            _input = mel_out

        mel_outs = torch.stack(mel_outs, dim=1)
        stop_outs = torch.stack(stop_outs, dim=1).squeeze()
        attn_weights = torch.stack(attn_weights, dim=1)
        mel_residual = self.postnet(mel_outs)
        return mel_outs, mel_residual, stop_outs, attn_weights



class Tacotron2(nn.Module):
    def __init__(self, config):
        super(Tacotron2, self).__init__()

        self.config = config

        self.encoder = Encoder(config)
        self.decoder = Decoder(config)

    def forward(self, text, input_lengths, mels, encoder_mask, decoder_mask):

        encoder_padded_outputs = self.encoder(text, input_lengths)
        mel_outs, mel_residual, stop_tokens, attention_weights = self.decoder(
            encoder_padded_outputs, encoder_mask, mels, decoder_mask
        )

        mel_postnet_out = mel_outs + mel_residual

        return mel_outs, mel_postnet_out, stop_tokens, attention_weights 
    
    @torch.inference_mode()
    def inference(self, text, max_decode_steps=1000):
        
        if text.ndim == 1:
            text = text.unsqueeze(0)

        assert text.shape[0] == 1, "Inference only written for Batch Size of 1"
        encoder_outputs = self.encoder(text)
        mel_outs, mel_residual, stop_outs, attention_weights = self.decoder.inference(
            encoder_outputs, max_decode_steps=max_decode_steps
        )

        mel_postnet_out = mel_outs + mel_residual

        return mel_postnet_out, attention_weights

        
if __name__ == "__main__":

    from dataset import TTSDataset, TTSCollator

    dataset = TTSDataset("data/test_metadata.csv")
    loader = torch.utils.data.DataLoader(dataset, batch_size=4, collate_fn=TTSCollator())
    for text_padded, input_lengths, mel_padded, gate_padded, encoder_mask, decoder_mask in loader:

        config = Tacotron2Config()
        model = Tacotron2(config)
        print(model)
        # decoder(encoded_outputs, )

        break
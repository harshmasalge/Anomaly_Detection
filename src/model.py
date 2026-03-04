import torch
import torch.nn as nn

class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features, hidden_dim=64, latent_dim=16, num_layers=2):
        super(LSTMAutoencoder, self).__init__()
        
        self.n_features = n_features
        self.seq_len = None # Determined by input dynamically
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        
        # Encoder
        self.encoder_lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0
        )
        # Latent representation layer
        self.encoder_linear = nn.Linear(hidden_dim, latent_dim)
        
        # Decoder
        self.decoder_linear = nn.Linear(latent_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0
        )
        self.decoder_output = nn.Linear(hidden_dim, n_features)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, n_features)
        batch_size, seq_len, _ = x.shape
        
        # --- Encoder ---
        # output shape: (batch_size, seq_len, hidden_dim)
        # hidden shape: (num_layers, batch_size, hidden_dim)
        encoder_output, (hidden_n, cell_n) = self.encoder_lstm(x)
        
        # Take the hidden state of the last layer to represent the whole sequence
        # hidden_n[-1] shape: (batch_size, hidden_dim)
        last_hidden = hidden_n[-1]
        
        # Latent vector
        latent = self.encoder_linear(last_hidden) # (batch_size, latent_dim)
        
        # --- Decoder ---
        # Decode latent vector back to hidden dim
        decoded_hidden = self.decoder_linear(latent) # (batch_size, hidden_dim)
        
        # Repeat the decoded hidden vector seq_len times to feed to LSTM
        # Shape: (batch_size, seq_len, hidden_dim)
        repeated_hidden = decoded_hidden.unsqueeze(1).repeat(1, seq_len, 1)
        
        # Run decoder LSTM
        decoder_output, _ = self.decoder_lstm(repeated_hidden)
        
        # Output layer maps hidden_dim to n_features for each time step
        # output shape: (batch_size, seq_len, n_features)
        reconstructed = self.decoder_output(decoder_output)
        
        return reconstructed

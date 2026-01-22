import torch
import torch.nn as nn

# Input to the forward of the transformer block must have the shape (batch_size, num_tokens, embed_size)

class LayerNorm(nn.Module):
    def __init__(self, embedding_size):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(embedding_size))
        self.shift = nn.Parameter(torch.zeros(embedding_size))

    def forward(self, x):
        # x can have size of (batch_size, num_tokens, embedding_size)
        var, mean = torch.var_mean(x, keepdim = True)
        x = (x - mean)/var.clip(1e-8)
        return (self.scale * x) + self.shift
    
class GELU(nn.Module):
    def __init___(self):
        super().__init__()
    
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(torch.sqrt(torch.tensor(2/torch.pi)) * (x + 0.044715 * (x ** 3))))

    
class FeedForwardNetwork(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(config["embedding_size"], config["embedding_size"] * 4),
            GELU(),
            nn.Linear(config["embedding_size"] * 4, config["embedding_size"]),
            )
        
    def forward(self, x):
        x = self.ffn(x)
        return x

# Input to the forward of the transformer block must have the shape (batch_size, num_tokens, embed_size)
class TransformerBlock(nn.Module):
    def __init__(self, d_in, config):
        super().__init__()
        self.context_length = config["context_length"]
        self.num_heads = config["num_heads"]
        self.head_dim = config["head_dim"]
        self.qkv = nn.Linear(config["embedding_size"], self.head_dim * self.num_heads * 3, bias = config["qkv_bias"])
        self.proj = nn.Linear(self.head_dim * self.num_heads, d_in)
        self.mask = torch.triu(torch.ones(self.context_length, self.context_length), diagonal=1).bool()
        self.dropout_emb = nn.Dropout(config["dropout_rate"])
        self.ffn = FeedForwardNetwork(config)

        self.drop_shortcut = nn.Dropout(config["dropout_rate"])
        self.layer_norm_1 = LayerNorm(config["embedding_size"])
        self.layer_norm_2 = LayerNorm(config["embedding_size"])

    def compute_multihead_attention(self, x):
        x = x[:,:self.context_length,:] # Output is (batch_size, context_length, embedding_size)
        batch_size, num_tokens, _ = x.shape
        assert self.context_length >= num_tokens
        qkv = self.qkv(x)
        qkv = qkv.view(batch_size, num_tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4) # Output is (3, batch_size, num_heads, num_tokens, head_dim)
        assert qkv.shape == torch.Size([3, batch_size, self.num_heads, num_tokens, self.head_dim])
        queries, keys, values = qkv.unbind(dim = 0) # unbind returns a tuple of all slices along a given dimension
        attention = queries @ keys.transpose(-2, -1) # Output is (batch_size, num_heads, num_tokens, num_tokens)
        assert attention.shape == torch.Size([batch_size, self.num_heads, num_tokens, num_tokens])
        attention.masked_fill_(self.mask[:num_tokens, :num_tokens], -torch.inf)
        attention = attention/(self.head_dim ** 0.5)
        attention = torch.softmax(attention, dim=-1)
        attention = self.dropout_emb(attention)
        context = attention @ values # Output is (batch_size, num_heads, num_tokens, head_dim)
        context = context.transpose(1, 2) # Output is (batch_size, num_tokens, num_heads, head_dim)
        context = context.contiguous().view(batch_size, num_tokens, self.num_heads * self.head_dim)
        context = self.proj(context)
        return context
    
    def forward(self, x):
        x_shortcut = x
        x = self.layer_norm_1(x)
        x = self.compute_multihead_attention(x)
        x = self.drop_shortcut(x)
        x = x + x_shortcut

        x_shortcut = x
        x = self.layer_norm_2(x)
        x = self.ffn(x)
        x = self.drop_shortcut(x)
        x = x + x_shortcut
        return x
    
class GPTModel(nn.Module):
  def __init__(self, config):
    super().__init__()
    self.config = config
    device = config["device"]
    self.context_length = config["context_length"]
    self.token_embedding = nn.Embedding(config["vocab_size"], config["embedding_size"])
    self.transformer_blocks = nn.Sequential(*[TransformerBlock(config["embedding_size"], config) for _ in range(config["num_transformer_blocks"])])
    if config["positional_embedding_type"] == "train_embedding":
      self.positional_embedding = nn.Embedding(self.context_length, config["embedding_size"])
    elif config["positional_embedding_type"] == "sinusoidal":
      self.positional_embedding = torch.arange(self.context_length).unsqueeze(1) / (10000 ** ((2 * (torch.arange(config["embedding_size"])//2))/config["embedding_size"])).unsqueeze(0)
      self.positional_embedding[:,0::2] = torch.sin(self.positional_embedding[:,0::2])
      self.positional_embedding[:,1::2] = torch.cos(self.positional_embedding[:,1::2])
    self.dropout_emb = nn.Dropout(config["dropout_rate"])
    self.layer_norm = LayerNorm(config["embedding_size"])
    self.final_layer = nn.Linear(config["embedding_size"], config["vocab_size"], bias=False)

    self.transformer_blocks.to(device)
    self.positional_embedding.to(device)
    self.dropout_emb.to(device)
    self.layer_norm.to(device)

      
  def forward(self, x):
    # x has a shape of (batch_size, num_tokens)
    x = x[:,:self.context_length]
    _, num_tokens = x.shape
    if self.config["positional_embedding_type"] == "train_embedding":
      x = self.token_embedding(x) + self.positional_embedding(torch.arange(num_tokens)).unsqueeze(0)
    elif self.config["positional_embedding_type"] == "sinusoidal":
      x = self.token_embedding(x) + self.positional_embedding[:num_tokens,].unsqueeze(0)
    x = self.dropout_emb(x)

    x = self.transformer_blocks(x)
    x = self.layer_norm(x)
    logits = self.final_layer(x)

    return logits
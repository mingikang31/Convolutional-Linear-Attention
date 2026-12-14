"""Convolutional Linear Attention (CLA) Layer implementation in PyTorch."""

import torch 
import torch.nn as nn 
import torch.nn.functional as F

"""Convolutional Linear Attention for Text (batch, seq_len, embed_dim)"""
class ConvolutionalLinearAttention(nn.Module):
    def __init__(self, 
                 d_hidden, 
                 conv_in, 
                 conv_out, 
                 

                 d_hidden_in=768, d_hidden_out=768 , attention_dropout=0.0): 
        self.d_hidden_in = d_hidden_in
        self.d_hidden_out = d_hidden_out 

        self.W_q = nn.Linear(d_hidden, )
        self.W_k = nn.Linear(d_hidden, )

        

        self.dropout = nn.Dropout(attention_dropout)

    def phi(self, x):
        return F.elu(x) + 1 


    def forward(self, x):
        pass


        



"""Multi-head Convolutional Linear Attention for Text (batch, seq_len, embed_dim)"""




class MultiHeadConvolutionalLinearAttention(nn.Module):
    def __init__(self, d_hidden, num_heads, attention_dropout=0.1):
        super(MultiHeadConvolutionalLinearAttention, self).__init__()

        assert d_hidden % num_heads == 0, "d_hidden must be divisible by num_heads"

        self.d_hidden = d_hidden 
        self.num_heads = num_heads 
        self.head_dim = d_hidden // num_heads 
        self.scale = self.head_dim ** - 0.5

        # Linear Projections for Q, K, V 
        self.W_q = nn.Linear(d_hidden, d_hidden, bias=False)
        self.W_k = nn.Linear(d_hidden, d_hidden, bias=False)
        self.W_v = nn.Linear(d_hidden, d_hidden, bias=False)

        self.dropout = nn.Dropout(attention_dropout)

    def split_head(self, x):
        batch_size, seq_length, d_hidden = x.size() 
        return x.view(batch_size, seq_length, self.num_heads, self.d_k).transpose(1, 2) # (B, num_heads, seq_length, d_k)

    def combine_heads(self, x):
        batch_size, _, seq_length, d_k = x.size() 
        return x.transpose(1, 2).contiguous().view(batch_size, seq_length, self.d_hidden)

    def phi(self, x):
        return F.elu(x) + 1 # Can be replaced with other positive activation functions

    def forward(self, x, mask=None):
        # x: (B, seq_length, d_hidden)
        Q = self.split_head(self.W_q(x)) # (B, num_heads, seq_length, d_k)
        K = self.split_head(self.W_k(x)) # (B, num_heads, seq_length, d_k)
        V = self.split_head(self.W_v(x)) # (B, num_heads, seq_length, d_k)

        # Apply the positive activation function
        Q = self.phi(Q) 
        K = self.phi(K)

        # Compute the attention scores
        KV = torch.einsum('bhld,bhmd->bhlm', K, V) # (B, num_heads, seq_length, d_k)
        Z = 1 / torch.einsum('bhld,bhld->bhl', Q, K.sum(dim=2)) # (B, num_heads, seq_length)

        # Compute the output
        output = torch.einsum('bhld,bhlm->bhld', Q * Z.unsqueeze(-1), KV) # (B, num_heads, seq_length, d_k)
        output = self.combine_heads(output) # (B, seq_length, d_hidden)

        return output
    

    

"""CLA for 1D inputs (Batch, channels, seq_len)"""






"""CLA for 2D inputs (Batch, channels, height, width)"""

"""CLA for 3D inputs (Batch, channels, depth, height, width)"""

class ConvolutionalLinearAttention3D(nn.Module):
    def __init__(self, d_hidden, num_heads, attention_dropout=0.1):
        super(ConvolutionalLinearAttention3D, self).__init__()

        assert d_hidden % num_heads == 0, "d_hidden must be divisible by num_heads"

        self.d_hidden = d_hidden 
        self.num_heads = num_heads 
        self.head_dim = d_hidden // num_heads 
        self.scale = self.head_dim ** - 0.5

        # Linear Projections for Q, K, V 
        self.W_q = nn.Conv3d(d_hidden, d_hidden, kernel_size=1, bias=False)
        self.W_k = nn.Conv3d(d_hidden, d_hidden, kernel_size=1, bias=False)
        self.W_v = nn.Conv3d(d_hidden, d_hidden, kernel_size=1, bias=False)

        self.dropout = nn.Dropout(attention_dropout)

    def split_head(self, x):
        batch_size, channels, depth, height, width = x.size() 
        return x.view(batch_size, channels // self.num_heads, self.num_heads, depth * height * width).transpose(1, 2) # (B, num_heads, seq_length, d_k)

    def combine_heads(self, x):
        batch_size, _, seq_length, d_k = x.size() 
        return x.transpose(1, 2).contiguous().view(batch_size, self.d_hidden, *x.shape[2:])
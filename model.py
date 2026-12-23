import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# modern (Llama-style) replacements, each switched on by an option in GPT:
#   norm="rmsnorm"  -> RMSNorm instead of LayerNorm
#   pos="rope"      -> rotary position embeddings instead of a learned pos_emb table
#   mlp="swiglu"    -> gated SwiGLU MLP instead of the GELU MLP
#   n_kv_heads=2    -> grouped-query attention: query heads share fewer key/value heads
# the defaults ("layernorm", "learned", "gelu") are the original GPT-2 model.
# attn="sdpa" computes the same attention with PyTorch's fused function instead of
# the step-by-step version; it changes speed and memory, not what the model computes

class RMSNorm(nn.Module):
    # LayerNorm subtracts the mean, divides by the std, then scales and shifts.
    # RMSNorm skips the mean and the shift: it only divides by the root-mean-square
    # and scales. cheaper, and works as well in practice
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight

def make_norm(norm, d_model):
    if norm == "layernorm":
        return nn.LayerNorm(d_model)
    if norm == "rmsnorm":
        return RMSNorm(d_model)
    raise ValueError(f"unknown norm {norm!r}")

class Rotary(nn.Module):
    # RoPE: instead of adding a position vector to the token embedding, rotate q and k
    # by an angle that grows with position. each pair of dimensions (0,1), (2,3), ...
    # rotates at its own speed. the dot product q_i . k_j then depends only on the
    # distance i - j, so attention sees relative position directly
    def __init__(self, d_head, max_seq_len, base=10000):
        super().__init__()
        # one frequency per dimension pair: fast for the first pairs, slow for the last
        inv_freq = 1.0 / (base ** (torch.arange(0, d_head, 2).float() / d_head))
        # angle for every (position, pair): (max_seq_len, d_head / 2)
        angles = torch.outer(torch.arange(max_seq_len).float(), inv_freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x, offset=0):
        # x: (B, n_heads, T, d_head). offset is the position of the first of the T vectors:
        # 0 in training, and the number of cached tokens when generating with a KV cache
        T = x.shape[-2]
        cos, sin = self.cos[offset:offset + T], self.sin[offset:offset + T]
        # split each vector into its pairs and rotate every pair by its angle
        x1, x2 = x[..., 0::2], x[..., 1::2]
        rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return rotated.flatten(-2)

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, max_seq_len=1024, dropout=0.0, rope=False,
                 n_kv_heads=None, attn="manual"):
        super().__init__()
        assert d_model % n_heads == 0
        if attn not in ("manual", "sdpa"):
            raise ValueError(f"unknown attn {attn!r}")
        self.attn_impl = attn

        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # grouped-query attention (GQA): the n_heads query heads share n_kv_heads key/value
        # heads, n_heads // n_kv_heads query heads per group. this shrinks the k/v
        # projections and, above all, the KV cache. n_kv_heads == n_heads is ordinary
        # multi-head attention; n_kv_heads == 1 is multi-query attention (MQA)
        self.n_kv_heads = n_kv_heads or n_heads
        assert n_heads % self.n_kv_heads == 0, "n_heads must be a multiple of n_kv_heads"
        self.n_groups = n_heads // self.n_kv_heads
        self.kv_dim = self.n_kv_heads * self.d_head

        # one combined projection for q, k, v for efficiency. q always has d_model outputs;
        # k and v have kv_dim each, which is d_model again without GQA (so 3 * d_model)
        self.qkv_proj = nn.Linear(d_model, d_model + 2 * self.kv_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # causal mask to enforce sequential training and prediction
        causal_mask = torch.tril(torch.ones(max_seq_len, max_seq_len)).bool()
        self.register_buffer("causal_mask", causal_mask, persistent=False)

        self.rotary = Rotary(self.d_head, max_seq_len) if rope else None

    def forward(self, x, cache=None):
        # cache is None in training. when generating, it is this layer's dict holding the
        # k and v of every earlier token, so only the new tokens need computing (KV cache)
        # batch, sequence length, and d_model
        B, T, C = x.shape
        # how many tokens are already cached; the new ones start at this position
        past = cache["len"] if cache else 0

        # (B, T, C + 2*kv_dim)
        qkv = self.qkv_proj(x)
        # q: (B, T, C), k and v: (B, T, kv_dim)
        q, k, v = qkv.split([self.d_model, self.kv_dim, self.kv_dim], dim=-1)

        # splitting into attention heads: n_heads for q, n_kv_heads for k and v
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)

        # RoPE puts position into q and k only; v carries content and is left alone
        if self.rotary is not None:
            q = self.rotary(q, offset=past)
            k = self.rotary(k, offset=past)

        # KV cache: earlier tokens' k and v never change (causal attention means a token
        # only sees what came before it), so store them and add the new ones.
        # q is only needed for the new tokens, since only they need an output.
        # the cache is one buffer with room for max_seq_len tokens, made on the first
        # call. each call writes its new k and v into the next free slots, so nothing
        # is copied; torch.cat would copy the whole cache into a new tensor every step
        if cache is not None:
            if not cache:
                shape = (B, self.n_kv_heads, self.max_seq_len, self.d_head)
                cache["k"], cache["v"] = k.new_zeros(shape), v.new_zeros(shape)
            cache["k"][:, :, past:past + T] = k
            cache["v"][:, :, past:past + T] = v
            cache["len"] = past + T
            # attention uses the filled slots only: a view of the buffer, not a copy
            k, v = cache["k"][:, :, :past + T], cache["v"][:, :, :past + T]

        # the T queries sit at positions past .. past+T-1, so they need those rows of
        # the causal mask, and columns for every key up to past+T
        mask = self.causal_mask[past:past + T, :past + T]

        if self.attn_impl == "sdpa":
            # one fused call for everything below: scale, mask, softmax, dropout, @ v.
            # enable_gqa lets each query head use its group's kv head without our
            # repeat_interleave copy. on CUDA it runs FlashAttention, which is faster and
            # never stores the (T, T) score matrix. on MPS (measured here) training speed
            # and memory are the same as manual, but generation is ~2x faster: the manual
            # ops slow down when the number of cached keys changes every step, this doesn't
            out = F.scaled_dot_product_attention(
                q, k, v,
                # with no cached tokens this is the plain causal mask, which SDPA builds
                # itself; one new token may see every cached token, so needs no mask
                attn_mask=None if past == 0 or T == 1 else mask,
                is_causal=(past == 0 and T > 1),
                dropout_p=self.dropout.p if self.training else 0.0,
                enable_gqa=self.n_groups > 1,
            )
        else:
            # GQA: give every query head its group's k and v. repeat_interleave copies
            # each kv head n_groups times in a row, so query heads 0..n_groups-1 use kv
            # head 0, the next n_groups use kv head 1, and so on. this happens after the
            # cache, so the cache keeps only the n_kv_heads heads; that is the memory saving
            if self.n_groups > 1:
                k = k.repeat_interleave(self.n_groups, dim=1)
                v = v.repeat_interleave(self.n_groups, dim=1)

            # scaled dot-product attention. q: (B, H, T, d_head), k: (B, H, past + T, d_head)
            attn_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
            attn_scores = attn_scores.masked_fill(~mask, float('-inf'))
            attn_weights = F.softmax(attn_scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            out = attn_weights @ v

        # merge heads back into (B, T, C)
        out = out.transpose(1, 2). contiguous().view(B, T, C)
        return self.out_proj(out)

class MLP(nn.Module):
    def __init__(self, d_model, expansion=4, dropout=0.0):
        super().__init__()
        d_hidden = expansion * d_model
        self.net = nn.Sequential(
            nn.Linear(d_model, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_model),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)

class SwiGLU(nn.Module):
    # gated MLP: one projection (gate) decides how much of another (up) to let through,
    # per hidden unit. SiLU(x) = x * sigmoid(x) is a smooth GELU-like activation.
    # three matrices instead of two, so the hidden size is 8/3 * d_model rather than
    # 4 * d_model to keep the parameter count about the same as the GELU MLP
    def __init__(self, d_model, dropout=0.0):
        super().__init__()
        d_hidden = int(8 * d_model / 3)
        self.gate = nn.Linear(d_model, d_hidden)
        self.up = nn.Linear(d_model, d_hidden)
        self.down = nn.Linear(d_hidden, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.down(F.silu(self.gate(x)) * self.up(x)))

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, max_seq_len=1024, dropout=0.0,
                 norm="layernorm", rope=False, mlp="gelu", n_kv_heads=None, attn="manual"):
        super().__init__()
        self.ln1 = make_norm(norm, d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, max_seq_len, dropout, rope,
                                           n_kv_heads, attn)
        self.ln2 = make_norm(norm, d_model)
        if mlp == "gelu":
            self.mlp = MLP(d_model, dropout=dropout)
        elif mlp == "swiglu":
            self.mlp = SwiGLU(d_model, dropout=dropout)
        else:
            raise ValueError(f"unknown mlp {mlp!r}")
    def forward(self, x, cache=None):
        # pre-norm and residual to normalize before the sublayer
        x = x + self.attn(self.ln1(x), cache)
        x = x + self.mlp(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=4,
                 max_seq_len=256, dropout=0.0,
                 norm="layernorm", pos="learned", mlp="gelu", n_kv_heads=None,
                 attn="manual"):
        super().__init__()
        self.max_seq_len = max_seq_len

        self.token_emb = nn.Embedding(vocab_size, d_model)
        # with RoPE, position goes into attention instead, so there is no pos_emb table
        if pos == "learned":
            self.pos_emb = nn.Embedding(max_seq_len, d_model)
        elif pos == "rope":
            self.pos_emb = None
        else:
            raise ValueError(f"unknown pos {pos!r}")
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, max_seq_len, dropout,
                             norm=norm, rope=(pos == "rope"), mlp=mlp, n_kv_heads=n_kv_heads,
                             attn=attn)
            for _ in range(n_layers)
        ])

        self.ln_f = make_norm(norm, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, caches=None):
        # B: batch size, T: length of sequences (context window)
        # caches: None in training; in generation, one dict per block (see generate)
        B, T = idx.shape
        past = caches[0]["len"] if caches and caches[0] else 0
        assert past + T <= self.max_seq_len, \
            f"sequence length {past + T} exceeds max_seq_len {self.max_seq_len}"

        x = self.token_emb(idx)
        if self.pos_emb is not None:
            positions = torch.arange(past, past + T, device=idx.device)
            x = x + self.pos_emb(positions)
        x = self.drop(x)

        for i, block in enumerate(self.blocks):
            x = block(x, caches[i] if caches is not None else None)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, eot_id=None,
                 use_cache=True):
        # with the cache, the prompt is run once to fill it, then each step feeds in only
        # the one new token instead of the whole sequence again
        caches = [{} for _ in self.blocks] if use_cache else None
        new_tokens = idx
        for _ in range(max_new_tokens):
            if use_cache and idx.shape[1] <= self.max_seq_len:
                logits, _ = self(new_tokens, caches=caches)
            else:
                # the model has no positions past max_seq_len, so once the text is longer
                # than that, recompute from the last max_seq_len tokens each step
                # (sliding window), as without a cache
                logits, _ = self(idx[:, -self.max_seq_len:])
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            new_tokens = next_id
            # stop once every sequence in the batch has produced <|endoftext|>
            if eot_id is not None and (next_id == eot_id).all():
                break
        return idx

if __name__ == "__main__":
    torch.manual_seed(0)
    B, T, d_model, n_heads = 2, 16, 256, 8

    block = TransformerBlock(d_model, n_heads, max_seq_len=T)
    x = torch.randn(B, T, d_model)
    out = block(x)

    print("input shape: ", x.shape)
    print("output shape:", out.shape)
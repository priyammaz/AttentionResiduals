# Attention Residuals

<img src="kimi_attn_res_img.png" alt="Project diagram" width="500" />

`attn_res_gpt2.py` is a quick GPT2 model with **Attention Residuals**. It trains a standard GPT2 model and an Attention Residual GPT2 model on a bit of FineWeb to measure any gains. 

### The Main Idea

Normal Transformers adds every sublayer's output into one residual stream, so each layer sees a fixed, equal-weighted sum of everything before it. Attention Residuals keeps earlier outputs as separate sources, and each sublayer can learn a **softmax over depth** of those sources. 

```
keys    = RMSNorm(source)        
scores  = keys @ query             
input   = softmax(scores) @ sources
```

It's ordinary attention, turned to run over layers instead of tokens:

- **Keys are the sources themselves, RMS-normalized** (with no learned scale). Without the norm,
  the softmax would favour whichever layer has the largest activations. With it, a source's score
  depends on its direction, not its size. The values being mixed are the original, un-normalized
  sources.
- **The query is a learned pseudo-query**, not something computed from the token. Each sublayer
  has its own, so every block has two: one for its attention input and one for its MLP input.
  The queries start at zero, so at init every sublayer reads a plain average of its sources.

### Block Attention Residuals

Keeping every sublayer output as its own source costs memory, so transformer blocks are grouped (`attn_res_group_size`). Some annoying naming, a "group" here is what the paper calls a "block", to us a "block" is one transformer block. The sources are then:

- The token embeddings
- one completed group source per finished group, the sum of all sublayer outputs (residual stream) of that group

Within the current group, each sublayer's output is added to a running **partial sum** like a normal residual stream. What a sublayer *reads* is still not a plain sum though, its input is a softmax-weighted mix over the embedding, every completed-group source, and the current partial sum.


```
input = softmax over [emb, g0, g1, ..., partial]   (weights from this sublayer's own query)
```

The partial sum is the only source that changes inside a group, because it grows after every
sublayer. When the group finishes, its partial sum is frozen as a new source and the next group
starts from an empty one. With 6 blocks in groups of 2:

```
group 0 (blocks 0,1):  reads [emb]          + partial of group 0
group 1 (blocks 2,3):  reads [emb, g0]      + partial of group 1
group 2 (blocks 4,5):  reads [emb, g0, g1]  + partial of group 2
final output:          reads [emb, g0, g1, g2]
```

So attention happens across groups, the summing happens inside a group and the number of sources is 1 + num_groups. 

### Two Phase Attention Residuals

Look at group 2 from above. All four of its sublayers (attention and MLP of blocks 4 and 5) read the same completed sources `[emb, g0, g1]` and only the partial sum differs between them (as we have the partial after attention and another partial after the MLP). The one phase version recomputes softmax over `[emb, g0, g1]` every time. The two-phase splits each sublayer's softmax into the shared part and the changing part (using online softmax)

1. **Phase 1, once per group:** mix the completed sources for all of the group's queries in one
   pass. For each query this gives `inter` (the weighted mix of completed sources) and `lse` (the
   log of that softmax's denominator).
2. **Phase 2, once per sublayer:** fold in the partial sum as one extra source. With `s_p` the
   partial sum's score:

   ```
   a = sigmoid(lse - s_p)             # share of the weight the completed sources keep
   h = a * inter + (1 - a) * partial
   ```

   This is exactly the full softmax over `[emb, g0, g1, partial]`. The full denominator is
   `exp(lse) + exp(s_p)`, so the completed sources together get `sigmoid(lse - s_p)`, split among
   themselves just as in `inter`, and the partial sum gets the rest. It's the same merge trick
   FlashAttention uses.

## Run

```bash
pip install torch datasets tiktoken matplotlib

python attn_res_gpt2.py                          # one GPU
torchrun --nproc_per_node 2 attn_res_gpt2.py     # multi-GPU (DDP)
```

## Results

Here are the results of a run on a 2 x A6000 system:

### Speed Test 
| group size | sources | one-phase | two-phase | speedup |
|---:|---:|---:|---:|---:|
| 1 | 33 | 319.0 ms | 183.4 ms | 1.74x |
| 2 | 17 | 187.2 ms | 89.8 ms | 2.09x |
| 4 | 9 | 121.0 ms | 72.4 ms | 1.67x |
| 8 | 5 | 87.9 ms | 66.2 ms | 1.33x |

As our group size becomes larger, we take softmax over a smaller depth which means there is less to recompute anyway, but the two-phase gives a nice speed bump in this naive implementation. For better performance we can build Triton kernels later!

### Loss Curve

<img src="out/loss.png" alt="Project diagram" width="500" />

Is this a game changer? No... But performance is performance, and we see that Attention Residuals train just a little faster than when we dont have them even at these small scale models which is nice to see!


